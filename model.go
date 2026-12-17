package unig2p

import (
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"slices"
	"sync"

	"github.com/yh2237/gograd/tensor"
)

// Option configures Load.
type Option func(*loadOptions) error

type loadOptions struct {
	workers int
}

// WithWorkers caps the number of CPU workers used for matrix multiplication.
// The default is runtime.GOMAXPROCS(0).
func WithWorkers(n int) Option {
	return func(o *loadOptions) error {
		if n < 1 {
			return fmt.Errorf("unig2p: workers must be positive, got %d", n)
		}
		o.workers = n
		return nil
	}
}

type byteCharEmbedding struct {
	byteEmb []float32 // [enc_vocab, d_model/2]
	proj    linear    // no bias
	norm    normWeights
	dw3     dwConv
	dw5     dwConv
	stemPW  linear
	pe      []float32 // [max_len, d_model]
}

type denseFFN struct {
	fc1 linear
	fc2 linear
}

type moeFFN struct {
	router linear
	sFC1   linear
	sFC2   linear
	eFC1   []*lazyLinear
	eFC2   []*lazyLinear
}

type encoderLayer struct {
	norm1 normWeights
	qkv   linear
	proj  linear
	normC normWeights
	dw    dwConv
	pw    linear
	norm2 normWeights
	dense *denseFFN
	moe   *moeFFN
}

type refinerBlock struct {
	norm1 normWeights
	dw    dwConv
	pw    linear
	norm2 normWeights
	fc1   linear
	fc2   linear
}

// Model is a loaded UniG2P-NAR model. It is safe for sequential and concurrent
// inference calls.
type Model struct {
	cfg      ModelConfig
	nar      NarConfig
	workers  int
	encVocab int
	decVocab int

	emb          byteCharEmbedding
	layers       []encoderLayer
	encNorm      normWeights
	upsampleProj linear
	refiners     []refinerBlock
	outNorm      normWeights
	ctcHead      linear

	interNorm      normWeights
	interUpsample  linear
	interHead      linear
	condProj       linear
	interNorm2     normWeights
	interUpsample2 linear
	interHead2     linear
	condProj2      linear

	mu     sync.RWMutex
	closed bool
}

type weightLoader struct {
	sf   *safeTensorsFile
	used map[string]bool
}

func (ld *weightLoader) read(name string, want ...int) ([]float32, error) {
	if ld.used[name] {
		return nil, fmt.Errorf("unig2p: tensor %s read twice", name)
	}
	values, shape, err := ld.sf.readFloat(name)
	if err != nil {
		return nil, fmt.Errorf("unig2p: load %s: %w", name, err)
	}
	if !slices.Equal(shape, want) {
		return nil, fmt.Errorf("unig2p: tensor %s has shape %v, want %v", name, shape, want)
	}
	ld.used[name] = true
	return values, nil
}

// readWeight reads a linear/matrix weight. Compact models may store a 2D
// weight as per-output-channel symmetric int8 values plus a float32 scale
// tensor named "<weight>.scale"; it is dequantized into float32 on load.
func (ld *weightLoader) readWeight(name string, want ...int) ([]float32, error) {
	if ld.used[name] {
		return nil, fmt.Errorf("unig2p: tensor %s read twice", name)
	}
	h, ok := ld.sf.entries[name]
	if !ok {
		return nil, fmt.Errorf("unig2p: load %s: missing tensor %s", name, name)
	}
	if !slices.Equal(h.Shape, want) {
		return nil, fmt.Errorf("unig2p: tensor %s has shape %v, want %v", name, h.Shape, want)
	}
	if h.DType != "I8" {
		values, shape, err := ld.sf.readFloat(name)
		if err != nil {
			return nil, fmt.Errorf("unig2p: load %s: %w", name, err)
		}
		if !slices.Equal(shape, want) {
			return nil, fmt.Errorf("unig2p: tensor %s has shape %v, want %v", name, shape, want)
		}
		ld.used[name] = true
		return values, nil
	}
	if len(want) != 2 {
		return nil, fmt.Errorf("unig2p: quantized tensor %s must be 2D, got shape %v", name, want)
	}
	out, in := want[0], want[1]
	scaleName := name + ".scale"
	if ld.used[scaleName] {
		return nil, fmt.Errorf("unig2p: tensor %s read twice", scaleName)
	}
	q, qshape, err := ld.sf.readInt8(name)
	if err != nil {
		return nil, fmt.Errorf("unig2p: load %s: %w", name, err)
	}
	if !slices.Equal(qshape, want) {
		return nil, fmt.Errorf("unig2p: tensor %s has shape %v, want %v", name, qshape, want)
	}
	scales, sshape, err := ld.sf.readFloat(scaleName)
	if err != nil {
		return nil, fmt.Errorf("unig2p: load %s: %w", scaleName, err)
	}
	if !slices.Equal(sshape, []int{out}) {
		return nil, fmt.Errorf("unig2p: tensor %s has shape %v, want [%d]", scaleName, sshape, out)
	}
	values := make([]float32, len(q))
	for row := 0; row < out; row++ {
		scale := scales[row]
		base := row * in
		for col := 0; col < in; col++ {
			values[base+col] = float32(q[base+col]) * scale
		}
	}
	ld.used[name] = true
	ld.used[scaleName] = true
	return values, nil
}

func readLinear(ld *weightLoader, prefix string, in, out int, bias bool) (linear, error) {
	l := linear{in: in, out: out}
	w, err := ld.readWeight(prefix+".weight", out, in)
	if err != nil {
		return linear{}, err
	}
	l.packed = tensor.PackB(w, out, in, true)
	if bias {
		b, err := ld.read(prefix+".bias", out)
		if err != nil {
			return linear{}, err
		}
		l.b = b
	}
	return l, nil
}

func (ld *weightLoader) readCompactWeight(name string, out, in int) ([]float32, []int8, []float32, error) {
	if ld.used[name] {
		return nil, nil, nil, fmt.Errorf("unig2p: tensor %s read twice", name)
	}
	h, ok := ld.sf.entries[name]
	if !ok {
		return nil, nil, nil, fmt.Errorf("unig2p: load %s: missing tensor %s", name, name)
	}
	want := []int{out, in}
	if !slices.Equal(h.Shape, want) {
		return nil, nil, nil, fmt.Errorf("unig2p: tensor %s has shape %v, want %v", name, h.Shape, want)
	}
	if h.DType != "I8" {
		values, shape, err := ld.sf.readFloat(name)
		if err != nil {
			return nil, nil, nil, fmt.Errorf("unig2p: load %s: %w", name, err)
		}
		if !slices.Equal(shape, want) {
			return nil, nil, nil, fmt.Errorf("unig2p: tensor %s has shape %v, want %v", name, shape, want)
		}
		ld.used[name] = true
		return values, nil, nil, nil
	}
	scaleName := name + ".scale"
	if ld.used[scaleName] {
		return nil, nil, nil, fmt.Errorf("unig2p: tensor %s read twice", scaleName)
	}
	q, qshape, err := ld.sf.readInt8(name)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("unig2p: load %s: %w", name, err)
	}
	if !slices.Equal(qshape, want) {
		return nil, nil, nil, fmt.Errorf("unig2p: tensor %s has shape %v, want %v", name, qshape, want)
	}
	scales, sshape, err := ld.sf.readFloat(scaleName)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("unig2p: load %s: %w", scaleName, err)
	}
	if !slices.Equal(sshape, []int{out}) {
		return nil, nil, nil, fmt.Errorf("unig2p: tensor %s has shape %v, want [%d]", scaleName, sshape, out)
	}
	ld.used[name] = true
	ld.used[scaleName] = true
	return nil, q, scales, nil
}

func readLazyLinear(ld *weightLoader, prefix string, in, out int, bias bool) (*lazyLinear, error) {
	l := &lazyLinear{in: in, out: out}
	w, q, scales, err := ld.readCompactWeight(prefix+".weight", out, in)
	if err != nil {
		return nil, err
	}
	l.w, l.q, l.scales = w, q, scales
	if bias {
		b, err := ld.read(prefix+".bias", out)
		if err != nil {
			return nil, err
		}
		l.b = b
	}
	return l, nil
}

func readNorm(ld *weightLoader, prefix string, dim int) (normWeights, error) {
	w, err := ld.read(prefix+".weight", dim)
	if err != nil {
		return normWeights{}, err
	}
	b, err := ld.read(prefix+".bias", dim)
	if err != nil {
		return normWeights{}, err
	}
	return normWeights{w: w, b: b}, nil
}

func readDWConv(ld *weightLoader, prefix string, channels, kernel int) (dwConv, error) {
	w, err := ld.read(prefix+".weight", channels, 1, kernel)
	if err != nil {
		return dwConv{}, err
	}
	b, err := ld.read(prefix+".bias", channels)
	if err != nil {
		return dwConv{}, err
	}
	return makeDWConv(w, b, channels, kernel), nil
}

func validateNarConfig(cfg ModelConfig) (NarConfig, error) {
	nar := cfg.Meta.NarConfig
	if cfg.Meta.Arch != "nar_ctc" {
		return nar, fmt.Errorf("unig2p: unsupported model architecture %q", cfg.Meta.Arch)
	}
	positive := []struct {
		name string
		v    int
	}{
		{"enc_vocab", nar.EncVocab},
		{"dec_vocab", nar.DecVocab},
		{"max_len", nar.MaxLen},
		{"d_model", nar.DModel},
		{"n_heads", nar.NHeads},
		{"n_layers", nar.NLayers},
		{"n_experts", nar.NExperts},
		{"d_expert", nar.DExpert},
		{"d_shared", nar.DShared},
		{"upsample", nar.Upsample},
		{"d_refiner", nar.DRefiner},
		{"n_refiner", nar.NRefiner},
		{"moe_every", nar.MoeEvery},
	}
	for _, p := range positive {
		if p.v <= 0 {
			return nar, fmt.Errorf("unig2p: nar_config.%s must be positive, got %d", p.name, p.v)
		}
	}
	if nar.DModel%2 != 0 {
		return nar, fmt.Errorf("unig2p: nar_config.d_model must be even, got %d", nar.DModel)
	}
	if nar.DModel%nar.NHeads != 0 {
		return nar, fmt.Errorf("unig2p: d_model %d is not divisible by n_heads %d", nar.DModel, nar.NHeads)
	}
	if cfg.Meta.NHeads != 0 && cfg.Meta.NHeads != nar.NHeads {
		return nar, fmt.Errorf("unig2p: meta.n_heads %d does not match nar_config.n_heads %d", cfg.Meta.NHeads, nar.NHeads)
	}
	if cfg.Meta.HeadDim != 0 && cfg.Meta.HeadDim != nar.DModel/nar.NHeads {
		return nar, fmt.Errorf("unig2p: meta.head_dim %d does not match d_model/n_heads %d", cfg.Meta.HeadDim, nar.DModel/nar.NHeads)
	}
	if nar.SelfCondCTC {
		if nar.SelfCondLayer < 0 || nar.SelfCondLayer >= nar.NLayers {
			return nar, fmt.Errorf("unig2p: nar_config.self_cond_layer %d is outside [0, %d)", nar.SelfCondLayer, nar.NLayers)
		}
		if nar.SelfCondLayer2 < -1 || nar.SelfCondLayer2 >= nar.NLayers {
			return nar, fmt.Errorf("unig2p: nar_config.self_cond_layer2 %d is outside [-1, %d)", nar.SelfCondLayer2, nar.NLayers)
		}
	}
	return nar, nil
}

// Load loads model.json and model.safetensors from dir.
func Load(dir string, opts ...Option) (*Model, error) {
	var lo loadOptions
	for _, opt := range opts {
		if opt == nil {
			continue
		}
		if err := opt(&lo); err != nil {
			return nil, err
		}
	}
	if lo.workers == 0 {
		lo.workers = runtime.GOMAXPROCS(0)
	}
	cfg, err := LoadConfig(dir)
	if err != nil {
		return nil, err
	}
	nar, err := validateNarConfig(cfg)
	if err != nil {
		return nil, err
	}

	path := filepath.Join(dir, "model.safetensors")
	sf, err := openSafeTensors(path)
	if err != nil {
		return nil, fmt.Errorf("unig2p: open %s: %w", path, err)
	}
	defer sf.close()
	ld := &weightLoader{sf: sf, used: make(map[string]bool)}

	half := nar.DModel / 2
	m := &Model{
		cfg:      cfg,
		nar:      nar,
		workers:  lo.workers,
		encVocab: nar.EncVocab,
		decVocab: nar.DecVocab,
		emb:      byteCharEmbedding{pe: positionalEncoding(nar.MaxLen, nar.DModel)},
	}

	if m.emb.byteEmb, err = ld.read("emb.byte_emb.weight", nar.EncVocab, half); err != nil {
		return nil, err
	}
	if m.emb.proj, err = readLinear(ld, "emb.proj", 4*half, nar.DModel, false); err != nil {
		return nil, err
	}
	if m.emb.norm, err = readNorm(ld, "emb.norm", nar.DModel); err != nil {
		return nil, err
	}
	if m.emb.dw3, err = readDWConv(ld, "emb.dw3", nar.DModel, 3); err != nil {
		return nil, err
	}
	if m.emb.dw5, err = readDWConv(ld, "emb.dw5", nar.DModel, 5); err != nil {
		return nil, err
	}
	if m.emb.stemPW, err = readLinear(ld, "emb.stem_pw", nar.DModel, nar.DModel, true); err != nil {
		return nil, err
	}

	m.layers = make([]encoderLayer, nar.NLayers)
	for i := range m.layers {
		prefix := fmt.Sprintf("layers.%d", i)
		var l encoderLayer
		if l.norm1, err = readNorm(ld, prefix+".norm1", nar.DModel); err != nil {
			return nil, err
		}
		if l.qkv, err = readLinear(ld, prefix+".qkv", nar.DModel, 3*nar.DModel, true); err != nil {
			return nil, err
		}
		if l.proj, err = readLinear(ld, prefix+".proj", nar.DModel, nar.DModel, true); err != nil {
			return nil, err
		}
		if l.normC, err = readNorm(ld, prefix+".norm_c", nar.DModel); err != nil {
			return nil, err
		}
		if l.dw, err = readDWConv(ld, prefix+".dw", nar.DModel, 5); err != nil {
			return nil, err
		}
		if l.pw, err = readLinear(ld, prefix+".pw", nar.DModel, nar.DModel, true); err != nil {
			return nil, err
		}
		if l.norm2, err = readNorm(ld, prefix+".norm2", nar.DModel); err != nil {
			return nil, err
		}
		if (i+1)%nar.MoeEvery == 0 {
			moe := &moeFFN{
				eFC1: make([]*lazyLinear, nar.NExperts),
				eFC2: make([]*lazyLinear, nar.NExperts),
			}
			if moe.router, err = readLinear(ld, prefix+".ffn.router", nar.DModel, nar.NExperts, false); err != nil {
				return nil, err
			}
			if moe.sFC1, err = readLinear(ld, prefix+".ffn.s_fc1", nar.DModel, nar.DShared, true); err != nil {
				return nil, err
			}
			if moe.sFC2, err = readLinear(ld, prefix+".ffn.s_fc2", nar.DShared, nar.DModel, true); err != nil {
				return nil, err
			}
			for e := 0; e < nar.NExperts; e++ {
				if moe.eFC1[e], err = readLazyLinear(ld, fmt.Sprintf("%s.ffn.e_fc1.%d", prefix, e), nar.DModel, nar.DExpert, true); err != nil {
					return nil, err
				}
				if moe.eFC2[e], err = readLazyLinear(ld, fmt.Sprintf("%s.ffn.e_fc2.%d", prefix, e), nar.DExpert, nar.DModel, true); err != nil {
					return nil, err
				}
			}
			l.moe = moe
		} else {
			d := &denseFFN{}
			if d.fc1, err = readLinear(ld, prefix+".ffn.fc1", nar.DModel, 2*nar.DModel, true); err != nil {
				return nil, err
			}
			if d.fc2, err = readLinear(ld, prefix+".ffn.fc2", 2*nar.DModel, nar.DModel, true); err != nil {
				return nil, err
			}
			l.dense = d
		}
		m.layers[i] = l
	}

	if m.encNorm, err = readNorm(ld, "enc_norm", nar.DModel); err != nil {
		return nil, err
	}
	if m.upsampleProj, err = readLinear(ld, "upsample_proj", nar.DModel, nar.Upsample*nar.DRefiner, true); err != nil {
		return nil, err
	}
	m.refiners = make([]refinerBlock, nar.NRefiner)
	for j := range m.refiners {
		prefix := fmt.Sprintf("refiners.%d", j)
		var r refinerBlock
		if r.norm1, err = readNorm(ld, prefix+".norm1", nar.DRefiner); err != nil {
			return nil, err
		}
		if r.dw, err = readDWConv(ld, prefix+".dw", nar.DRefiner, 5); err != nil {
			return nil, err
		}
		if r.pw, err = readLinear(ld, prefix+".pw", nar.DRefiner, nar.DRefiner, true); err != nil {
			return nil, err
		}
		if r.norm2, err = readNorm(ld, prefix+".norm2", nar.DRefiner); err != nil {
			return nil, err
		}
		if r.fc1, err = readLinear(ld, prefix+".fc1", nar.DRefiner, 2*nar.DRefiner, true); err != nil {
			return nil, err
		}
		if r.fc2, err = readLinear(ld, prefix+".fc2", 2*nar.DRefiner, nar.DRefiner, true); err != nil {
			return nil, err
		}
		m.refiners[j] = r
	}
	if m.outNorm, err = readNorm(ld, "out_norm", nar.DRefiner); err != nil {
		return nil, err
	}
	if m.ctcHead, err = readLinear(ld, "ctc_head", nar.DRefiner, nar.DecVocab, true); err != nil {
		return nil, err
	}
	if nar.SelfCondCTC {
		if m.interNorm, err = readNorm(ld, "inter_norm", nar.DModel); err != nil {
			return nil, err
		}
		if m.interUpsample, err = readLinear(ld, "inter_upsample", nar.DModel, nar.Upsample*nar.DRefiner, true); err != nil {
			return nil, err
		}
		if m.interHead, err = readLinear(ld, "inter_head", nar.DRefiner, nar.DecVocab, true); err != nil {
			return nil, err
		}
		if m.condProj, err = readLinear(ld, "cond_proj", nar.DecVocab, nar.DModel, true); err != nil {
			return nil, err
		}
		if nar.SelfCondLayer2 >= 0 {
			if m.interNorm2, err = readNorm(ld, "inter_norm_2", nar.DModel); err != nil {
				return nil, err
			}
			if m.interUpsample2, err = readLinear(ld, "inter_upsample_2", nar.DModel, nar.Upsample*nar.DRefiner, true); err != nil {
				return nil, err
			}
			if m.interHead2, err = readLinear(ld, "inter_head_2", nar.DRefiner, nar.DecVocab, true); err != nil {
				return nil, err
			}
			if m.condProj2, err = readLinear(ld, "cond_proj_2", nar.DecVocab, nar.DModel, true); err != nil {
				return nil, err
			}
		}
	}

	names := sf.names()
	var unused []string
	for _, name := range names {
		if !ld.used[name] {
			unused = append(unused, name)
		}
	}
	if len(unused) > 0 {
		return nil, fmt.Errorf("unig2p: unexpected tensors in %s: %v", path, unused)
	}
	if len(ld.used) != len(names) {
		return nil, fmt.Errorf("unig2p: loaded %d tensors, file has %d", len(ld.used), len(names))
	}
	return m, nil
}

// Close releases the model weights.
func (m *Model) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil
	}
	m.closed = true
	m.emb = byteCharEmbedding{}
	m.layers = nil
	m.encNorm = normWeights{}
	m.upsampleProj = linear{}
	m.refiners = nil
	m.outNorm = normWeights{}
	m.ctcHead = linear{}
	m.interNorm = normWeights{}
	m.interUpsample = linear{}
	m.interHead = linear{}
	m.condProj = linear{}
	m.interNorm2 = normWeights{}
	m.interUpsample2 = linear{}
	m.interHead2 = linear{}
	m.condProj2 = linear{}
	return nil
}

// GenerateIDs runs the model and returns [<bos>] + CTC-collapsed tokens + [<eos>].
func (m *Model) GenerateIDs(text, lang, fmtName string, overrides []OverrideRule) ([]int, error) {
	slots, err := m.cfg.EncodeInput(text, lang, fmtName, overrides)
	if err != nil {
		return nil, err
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.closed {
		return nil, errors.New("unig2p: model is closed")
	}
	raw, err := m.forwardRaw(slots)
	if err != nil {
		return nil, err
	}
	return m.cfg.CollapseCTCIDs(raw), nil
}

func (m *Model) forwardRaw(slots [][4]int) ([]int, error) {
	seq := len(slots)
	D := m.nar.DModel
	half := D / 2
	if seq < 3 {
		return nil, fmt.Errorf("unig2p: encoder input needs at least 3 slots, got %d", seq)
	}
	if seq > len(m.emb.pe)/D {
		return nil, fmt.Errorf("unig2p: encoder input has %d slots, model supports at most %d", seq, len(m.emb.pe)/D)
	}

	sc := scratchPool.Get().(*inferScratch)
	defer scratchPool.Put(sc)

	sc.e = ensureF32(sc.e, seq*4*half)
	e := sc.e
	for t, row := range slots {
		base := t * 4 * half
		for s := 0; s < 4; s++ {
			id := row[s]
			if id < 0 || id >= m.encVocab {
				return nil, fmt.Errorf("unig2p: input token id %d out of range [0, %d)", id, m.encVocab)
			}
			copy(e[base+s*half:base+(s+1)*half], m.emb.byteEmb[id*half:(id+1)*half])
		}
	}

	sc.y = m.emb.proj.forwardInto(sc.y, e, seq, m.workers)
	sc.x = layerNormInto(sc.x, sc.y, seq, D, m.emb.norm)
	x := sc.x
	cond := make([]float32, D)
	for d := 0; d < D; d++ {
		cond[d] = x[D+d] + x[2*D+d]
	}
	for t := 0; t < seq; t++ {
		row := x[t*D : (t+1)*D]
		per := m.emb.pe[t*D : (t+1)*D]
		for d := range row {
			row[d] += cond[d] + per[d]
		}
	}
	sc.c1 = m.emb.dw3.forwardInto(sc.c1, x, seq)
	sc.c2 = m.emb.dw5.forwardInto(sc.c2, x, seq)
	for i := range sc.c1 {
		sc.c1[i] = silu(sc.c1[i] + sc.c2[i])
	}
	sc.proj = m.emb.stemPW.forwardInto(sc.proj, sc.c1, seq, m.workers)
	for i := range x {
		x[i] += sc.proj[i]
	}

	for i := range m.layers {
		m.layers[i].forward(sc, x, seq, m.nar, m.workers)
		if m.nar.SelfCondCTC {
			if i == m.nar.SelfCondLayer {
				if err := m.applySelfCond(sc, x, seq, m.interNorm, m.interUpsample, m.interHead, m.condProj); err != nil {
					return nil, err
				}
			}
			if m.nar.SelfCondLayer2 >= 0 && i == m.nar.SelfCondLayer2 {
				if err := m.applySelfCond(sc, x, seq, m.interNorm2, m.interUpsample2, m.interHead2, m.condProj2); err != nil {
					return nil, err
				}
			}
		}
	}
	sc.y = layerNormInto(sc.y, x, seq, D, m.encNorm)

	bodyLen := seq - 3
	if bodyLen <= 0 {
		return nil, fmt.Errorf("unig2p: encoder input has no body tokens after header (slots=%d)", seq)
	}
	body := sc.y[3*D:]
	sc.u = m.upsampleProj.forwardInto(sc.u, body, bodyLen, m.workers)
	siluInPlace(sc.u)
	outSeq := bodyLen * m.nar.Upsample
	for j := range m.refiners {
		m.refiners[j].forward(sc, sc.u, outSeq, m.workers)
	}
	sc.refY = layerNormInto(sc.refY, sc.u, outSeq, m.nar.DRefiner, m.outNorm)
	sc.logits = m.ctcHead.forwardInto(sc.logits, sc.refY, outSeq, m.workers)

	ids := make([]int, outSeq)
	for t := 0; t < outSeq; t++ {
		ids[t] = argmaxFirst(sc.logits[t*m.decVocab : (t+1)*m.decVocab])
	}
	return ids, nil
}

func (m *Model) applySelfCond(sc *inferScratch, x []float32, seq int, norm normWeights, upsampleProj, interHead, condProj linear) error {
	D := m.nar.DModel
	bodyLen := seq - 3
	if bodyLen <= 0 {
		return fmt.Errorf("unig2p: encoder input has no body tokens after header (slots=%d)", seq)
	}
	sc.interX = layerNormInto(sc.interX, x[3*D:], bodyLen, D, norm)
	sc.interU = upsampleProj.forwardInto(sc.interU, sc.interX, bodyLen, m.workers)
	siluInPlace(sc.interU)
	up := m.nar.Upsample
	midSeq := bodyLen * up
	sc.interLogits = interHead.forwardInto(sc.interLogits, sc.interU, midSeq, m.workers)
	sc.interProbs = ensureF32(sc.interProbs, bodyLen*m.decVocab)
	clear(sc.interProbs)
	invUp := float32(1) / float32(up)
	for t := 0; t < bodyLen; t++ {
		acc := sc.interProbs[t*m.decVocab : (t+1)*m.decVocab]
		for u := 0; u < up; u++ {
			off := (t*up + u) * m.decVocab
			row := sc.interLogits[off : off+m.decVocab]
			softmaxInPlace(row)
			for j, p := range row {
				acc[j] += p
			}
		}
		for j := range acc {
			acc[j] *= invUp
		}
	}
	sc.interCond = condProj.forwardInto(sc.interCond, sc.interProbs, bodyLen, m.workers)
	for j, c := range sc.interCond {
		x[3*D+j] += c
	}
	return nil
}

func (l *encoderLayer) forward(sc *inferScratch, x []float32, seq int, nar NarConfig, workers int) {
	D := nar.DModel
	H := nar.NHeads
	hd := D / H

	sc.y = layerNormInto(sc.y, x, seq, D, l.norm1)
	sc.qkv = l.qkv.forwardInto(sc.qkv, sc.y, seq, workers)
	qkv := sc.qkv
	sc.attOut = ensureF32(sc.attOut, seq*D)
	attOut := sc.attOut
	clear(attOut)
	scale := float32(1 / math.Sqrt(float64(hd)))
	stride := 3 * D
	if workers > 1 && H > 1 && seq >= 16 {
		var wg sync.WaitGroup
		wg.Add(H)
		for h := 0; h < H; h++ {
			go func(h int) {
				defer wg.Done()
				off := h * hd
				localScore := make([]float32, seq)
				for i := 0; i < seq; i++ {
					qRow := qkv[i*stride+off : i*stride+off+hd]
					for j := 0; j < seq; j++ {
						kRow := qkv[j*stride+D+off : j*stride+D+off+hd]
						localScore[j] = dot4(qRow, kRow) * scale
					}
					softmaxInPlace(localScore)
					outRow := attOut[i*D+off : i*D+off+hd]
					for j := 0; j < seq; j++ {
						a := localScore[j]
						if a == 0 {
							continue
						}
						vRow := qkv[j*stride+2*D+off : j*stride+2*D+off+hd]
						axpy4(outRow, vRow, a)
					}
				}
			}(h)
		}
		wg.Wait()
	} else {
		sc.score = ensureF32(sc.score, seq)
		score := sc.score
		for h := 0; h < H; h++ {
			off := h * hd
			for i := 0; i < seq; i++ {
				qRow := qkv[i*stride+off : i*stride+off+hd]
				for j := 0; j < seq; j++ {
					kRow := qkv[j*stride+D+off : j*stride+D+off+hd]
					score[j] = dot4(qRow, kRow) * scale
				}
				softmaxInPlace(score)
				outRow := attOut[i*D+off : i*D+off+hd]
				for j := 0; j < seq; j++ {
					a := score[j]
					if a == 0 {
						continue
					}
					vRow := qkv[j*stride+2*D+off : j*stride+2*D+off+hd]
					axpy4(outRow, vRow, a)
				}
			}
		}
	}
	sc.proj = l.proj.forwardInto(sc.proj, attOut, seq, workers)
	for i := range x {
		x[i] += sc.proj[i]
	}

	sc.y = layerNormInto(sc.y, x, seq, D, l.normC)
	sc.c1 = l.dw.forwardInto(sc.c1, sc.y, seq)
	siluInPlace(sc.c1)
	sc.proj = l.pw.forwardInto(sc.proj, sc.c1, seq, workers)
	for i := range x {
		x[i] += sc.proj[i]
	}

	sc.y = layerNormInto(sc.y, x, seq, D, l.norm2)
	if l.moe != nil {
		l.moe.forward(sc, sc.y, x, seq, D, workers)
	} else {
		sc.ffnH = l.dense.fc1.forwardInto(sc.ffnH, sc.y, seq, workers)
		siluInPlace(sc.ffnH)
		sc.ffnOut = l.dense.fc2.forwardInto(sc.ffnOut, sc.ffnH, seq, workers)
		for i := range x {
			x[i] += sc.ffnOut[i]
		}
	}
}

func (m *moeFFN) forward(sc *inferScratch, y, x []float32, seq, dim, workers int) {
	sc.sharedH = m.sFC1.forwardInto(sc.sharedH, y, seq, workers)
	siluInPlace(sc.sharedH)
	sc.sharedOut = m.sFC2.forwardInto(sc.sharedOut, sc.sharedH, seq, workers)
	for i := range x {
		x[i] += sc.sharedOut[i]
	}

	experts := m.router.out
	sc.routerOut = m.router.forwardInto(sc.routerOut, y, seq, workers)
	sc.topIdx = ensureInt(sc.topIdx, seq)
	sc.topW = ensureF32(sc.topW, seq)
	if cap(sc.groups) < experts {
		sc.groups = make([][]int, experts)
	} else {
		sc.groups = sc.groups[:experts]
	}
	for e := 0; e < experts; e++ {
		sc.groups[e] = sc.groups[e][:0]
	}

	for t := 0; t < seq; t++ {
		probs := sc.routerOut[t*experts : (t+1)*experts]
		softmaxInPlace(probs)
		best := argmaxFirst(probs)
		sc.topIdx[t] = best
		sc.topW[t] = probs[best]
		sc.groups[best] = append(sc.groups[best], t)
	}

	active := make([]int, 0, experts)
	for e, idx := range sc.groups {
		if len(idx) > 0 {
			active = append(active, e)
		}
	}
	if workers > 1 && len(active) > 1 {
		nw := workers
		if nw > len(active) {
			nw = len(active)
		}
		var wg sync.WaitGroup
		wg.Add(nw)
		for w := 0; w < nw; w++ {
			go func(w int) {
				defer wg.Done()
				var xe, he, ye []float32
				for a := w; a < len(active); a += nw {
					e := active[a]
					idx := sc.groups[e]
					n := len(idx)
					xe = ensureF32(xe, n*dim)
					for k, t := range idx {
						copy(xe[k*dim:(k+1)*dim], y[t*dim:(t+1)*dim])
					}
					he = m.eFC1[e].forwardInto(he, xe, n, 1)
					siluInPlace(he)
					ye = m.eFC2[e].forwardInto(ye, he, n, 1)
					for k, t := range idx {
						axpy4(x[t*dim:(t+1)*dim], ye[k*dim:(k+1)*dim], sc.topW[t])
					}
				}
			}(w)
		}
		wg.Wait()
	} else {
		for _, e := range active {
			idx := sc.groups[e]
			n := len(idx)
			sc.xe = ensureF32(sc.xe, n*dim)
			for k, t := range idx {
				copy(sc.xe[k*dim:(k+1)*dim], y[t*dim:(t+1)*dim])
			}
			sc.he = m.eFC1[e].forwardInto(sc.he, sc.xe, n, 1)
			siluInPlace(sc.he)
			sc.ye = m.eFC2[e].forwardInto(sc.ye, sc.he, n, 1)
			for k, t := range idx {
				axpy4(x[t*dim:(t+1)*dim], sc.ye[k*dim:(k+1)*dim], sc.topW[t])
			}
		}
	}
}

func (r *refinerBlock) forward(sc *inferScratch, x []float32, seq, workers int) {
	dim := r.pw.in
	sc.refY = layerNormInto(sc.refY, x, seq, dim, r.norm1)
	sc.refC = r.dw.forwardInto(sc.refC, sc.refY, seq)
	siluInPlace(sc.refC)
	sc.refP = r.pw.forwardInto(sc.refP, sc.refC, seq, workers)
	for i := range x {
		x[i] += sc.refP[i]
	}
	sc.refY = layerNormInto(sc.refY, x, seq, dim, r.norm2)
	sc.refH = r.fc1.forwardInto(sc.refH, sc.refY, seq, workers)
	siluInPlace(sc.refH)
	sc.refP = r.fc2.forwardInto(sc.refP, sc.refH, seq, workers)
	for i := range x {
		x[i] += sc.refP[i]
	}
}
