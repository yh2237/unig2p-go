package unig2p

import (
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"slices"
	"sync"

	"github.com/yh2237/gograd/autograd"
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
	routerW []float32 // [n_experts, d_model], no bias
	sFC1    linear
	sFC2    linear
	eFC1    []linear
	eFC2    []linear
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

	mu     sync.RWMutex
	closed bool
}

type weightLoader struct {
	sf   *autograd.SafeTensorFile
	used map[string]bool
}

func (ld *weightLoader) read(name string, want ...int) ([]float32, error) {
	if ld.used[name] {
		return nil, fmt.Errorf("unig2p: tensor %s read twice", name)
	}
	values, shape, err := ld.sf.ReadF32(name)
	if err != nil {
		return nil, fmt.Errorf("unig2p: load %s: %w", name, err)
	}
	if !slices.Equal(shape, want) {
		return nil, fmt.Errorf("unig2p: tensor %s has shape %v, want %v", name, shape, want)
	}
	ld.used[name] = true
	return values, nil
}

func readLinear(ld *weightLoader, prefix string, in, out int, bias bool) (linear, error) {
	l := linear{in: in, out: out}
	w, err := ld.read(prefix+".weight", out, in)
	if err != nil {
		return linear{}, err
	}
	l.w = w
	if bias {
		b, err := ld.read(prefix+".bias", out)
		if err != nil {
			return linear{}, err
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
	return dwConv{w: w, b: b, channels: channels, kernel: kernel}, nil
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
	sf, err := autograd.OpenSafeTensorFile(path)
	if err != nil {
		return nil, fmt.Errorf("unig2p: open %s: %w", path, err)
	}
	defer sf.Close()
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
				eFC1: make([]linear, nar.NExperts),
				eFC2: make([]linear, nar.NExperts),
			}
			if moe.routerW, err = ld.read(prefix+".ffn.router.weight", nar.NExperts, nar.DModel); err != nil {
				return nil, err
			}
			if moe.sFC1, err = readLinear(ld, prefix+".ffn.s_fc1", nar.DModel, nar.DShared, true); err != nil {
				return nil, err
			}
			if moe.sFC2, err = readLinear(ld, prefix+".ffn.s_fc2", nar.DShared, nar.DModel, true); err != nil {
				return nil, err
			}
			for e := 0; e < nar.NExperts; e++ {
				if moe.eFC1[e], err = readLinear(ld, fmt.Sprintf("%s.ffn.e_fc1.%d", prefix, e), nar.DModel, nar.DExpert, true); err != nil {
					return nil, err
				}
				if moe.eFC2[e], err = readLinear(ld, fmt.Sprintf("%s.ffn.e_fc2.%d", prefix, e), nar.DExpert, nar.DModel, true); err != nil {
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

	names := sf.Names()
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

// Predict runs the model and decodes the predicted tokens into text.
func (m *Model) Predict(text, lang, fmtName string, overrides []OverrideRule) (string, error) {
	ids, err := m.GenerateIDs(text, lang, fmtName, overrides)
	if err != nil {
		return "", err
	}
	return m.cfg.DecodeIDs(ids), nil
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

	e := make([]float32, seq*4*half)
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

	x := m.emb.proj.forward(e, seq, m.workers)
	x = layerNorm(x, seq, D, m.emb.norm)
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
	c3 := m.emb.dw3.forward(x, seq)
	c5 := m.emb.dw5.forward(x, seq)
	for i := range c3 {
		c3[i] = silu(c3[i] + c5[i])
	}
	stem := m.emb.stemPW.forward(c3, seq, m.workers)
	for i := range x {
		x[i] += stem[i]
	}

	for i := range m.layers {
		x = m.layers[i].forward(x, seq, m.nar, m.workers)
	}
	x = layerNorm(x, seq, D, m.encNorm)

	bodyLen := seq - 3
	if bodyLen <= 0 {
		return nil, fmt.Errorf("unig2p: encoder input has no body tokens after header (slots=%d)", seq)
	}
	body := x[3*D:]
	u := m.upsampleProj.forward(body, bodyLen, m.workers)
	siluInPlace(u)
	outSeq := bodyLen * m.nar.Upsample
	for j := range m.refiners {
		u = m.refiners[j].forward(u, outSeq, m.workers)
	}
	u = layerNorm(u, outSeq, m.nar.DRefiner, m.outNorm)
	logits := m.ctcHead.forward(u, outSeq, m.workers)

	ids := make([]int, outSeq)
	for t := 0; t < outSeq; t++ {
		ids[t] = argmaxFirst(logits[t*m.decVocab : (t+1)*m.decVocab])
	}
	return ids, nil
}

func (l *encoderLayer) forward(x []float32, seq int, nar NarConfig, workers int) []float32 {
	D := nar.DModel
	H := nar.NHeads
	hd := D / H

	y := layerNorm(x, seq, D, l.norm1)
	qkv := l.qkv.forward(y, seq, workers)
	attOut := make([]float32, seq*D)
	score := make([]float32, seq)
	scale := float32(1 / math.Sqrt(float64(hd)))
	stride := 3 * D
	for h := 0; h < H; h++ {
		off := h * hd
		for i := 0; i < seq; i++ {
			qbase := i*stride + off
			for j := 0; j < seq; j++ {
				kbase := j*stride + D + off
				var dot float32
				for d := 0; d < hd; d++ {
					dot += qkv[qbase+d] * qkv[kbase+d]
				}
				score[j] = dot * scale
			}
			softmaxInPlace(score)
			outRow := attOut[i*D+off : i*D+off+hd]
			for j := 0; j < seq; j++ {
				a := score[j]
				if a == 0 {
					continue
				}
				vbase := j*stride + 2*D + off
				for d := 0; d < hd; d++ {
					outRow[d] += a * qkv[vbase+d]
				}
			}
		}
	}
	p := l.proj.forward(attOut, seq, workers)
	for i := range x {
		x[i] += p[i]
	}

	yc := layerNorm(x, seq, D, l.normC)
	c := l.dw.forward(yc, seq)
	siluInPlace(c)
	pw := l.pw.forward(c, seq, workers)
	for i := range x {
		x[i] += pw[i]
	}

	yf := layerNorm(x, seq, D, l.norm2)
	var fo []float32
	if l.moe != nil {
		fo = l.moe.forward(yf, seq, D, workers)
	} else {
		h := l.dense.fc1.forward(yf, seq, workers)
		siluInPlace(h)
		fo = l.dense.fc2.forward(h, seq, workers)
	}
	for i := range x {
		x[i] += fo[i]
	}
	return x
}

func (m *moeFFN) forward(y []float32, seq, dim, workers int) []float32 {
	h := m.sFC1.forward(y, seq, workers)
	siluInPlace(h)
	shared := m.sFC2.forward(h, seq, workers)

	experts := len(m.routerW) / dim
	topIdx := make([]int, seq)
	topW := make([]float32, seq)
	probs := make([]float32, experts)
	for t := 0; t < seq; t++ {
		xr := y[t*dim : (t+1)*dim]
		mx := float32(math.Inf(-1))
		for e := 0; e < experts; e++ {
			w := m.routerW[e*dim : (e+1)*dim]
			var dot float32
			for d := 0; d < dim; d++ {
				dot += xr[d] * w[d]
			}
			probs[e] = dot
			if dot > mx {
				mx = dot
			}
		}
		var sum float32
		for e, v := range probs {
			ev := float32(math.Exp(float64(v - mx)))
			probs[e] = ev
			sum += ev
		}
		inv := float32(1) / sum
		best := 0
		bestProb := float32(-1)
		for e := range probs {
			p := probs[e] * inv
			probs[e] = p
			if p > bestProb {
				bestProb = p
				best = e
			}
		}
		topIdx[t] = best
		topW[t] = bestProb
	}

	groups := make([][]int, experts)
	for t, e := range topIdx {
		groups[e] = append(groups[e], t)
	}
	routed := make([]float32, seq*dim)
	for e, idx := range groups {
		n := len(idx)
		if n == 0 {
			continue
		}
		xe := make([]float32, n*dim)
		for k, t := range idx {
			copy(xe[k*dim:(k+1)*dim], y[t*dim:(t+1)*dim])
		}
		he := m.eFC1[e].forward(xe, n, workers)
		siluInPlace(he)
		ye := m.eFC2[e].forward(he, n, workers)
		for k, t := range idx {
			w := topW[t]
			yo := routed[t*dim : (t+1)*dim]
			yr := ye[k*dim : (k+1)*dim]
			for d := 0; d < dim; d++ {
				yo[d] += yr[d] * w
			}
		}
	}
	for i := range routed {
		routed[i] += shared[i]
	}
	return routed
}

func (r *refinerBlock) forward(x []float32, seq, workers int) []float32 {
	dim := r.pw.in
	y := layerNorm(x, seq, dim, r.norm1)
	c := r.dw.forward(y, seq)
	siluInPlace(c)
	p := r.pw.forward(c, seq, workers)
	for i := range x {
		x[i] += p[i]
	}
	yf := layerNorm(x, seq, dim, r.norm2)
	h := r.fc1.forward(yf, seq, workers)
	siluInPlace(h)
	f := r.fc2.forward(h, seq, workers)
	for i := range x {
		x[i] += f[i]
	}
	return x
}
