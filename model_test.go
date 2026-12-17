package unig2p

import (
	"encoding/json"
	"math"
	"os"
	"runtime"
	"slices"
	"testing"

	"github.com/yh2237/gograd/tensor"
)

func TestLinearForward(t *testing.T) {
	l := linear{
		in:     3,
		out:    2,
		packed: tensor.PackB([]float32{1, 2, 3, -1, 0, 1}, 2, 3, true),
		b:      []float32{0.5, -0.5},
	}
	x := []float32{
		1, 0, 2,
		2, 1, -1,
	}
	got := l.forwardInto(nil, x, 2, 1)
	want := []float32{
		1*1 + 0*2 + 2*3 + 0.5,
		1*-1 + 0*0 + 2*1 - 0.5,
		2*1 + 1*2 + -1*3 + 0.5,
		2*-1 + 1*0 + -1*1 - 0.5,
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-6 {
			t.Fatalf("linear[%d] = %v, want %v (all got=%v)", i, got[i], want[i], got)
		}
	}
}

func TestLayerNormForward(t *testing.T) {
	dim := 3
	x := []float32{1, 2, 3, 10, 10, 10}
	n := normWeights{w: []float32{1, 1, 1}, b: []float32{0, 0, 0}}
	got := layerNormInto(nil, x, 2, dim, n)
	inv := float32(1 / math.Sqrt(2.0/3.0+float64(layerNormEps)))
	want := []float32{-inv, 0, inv, 0, 0, 0}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-5 {
			t.Fatalf("layernorm[%d] = %v, want %v (all got=%v)", i, got[i], want[i], got)
		}
	}

	n = normWeights{w: []float32{2, 2, 2}, b: []float32{1, 2, 3}}
	got = layerNormInto(nil, []float32{1, 2, 3}, 1, dim, n)
	want = []float32{-2*inv + 1, 2, 2*inv + 3}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-5 {
			t.Fatalf("affine layernorm[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestDepthwiseConvForward(t *testing.T) {
	c := makeDWConv([]float32{1, 2, 3, 4, 5, 6}, []float32{0.5, -1}, 2, 3)
	x := []float32{
		1, 10,
		2, 20,
		3, 30,
	}
	got := c.forwardInto(nil, x, 3)
	want := []float32{
		8.5, 169,
		14.5, 319,
		8.5, 229,
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-5 {
			t.Fatalf("dwconv[%d] = %v, want %v (all got=%v)", i, got[i], want[i], got)
		}
	}
}

func TestSiluAndSoftmax(t *testing.T) {
	if got := silu(0); got != 0 {
		t.Fatalf("silu(0) = %v", got)
	}
	want := float32(1 / (1 + math.Exp(-1)))
	if got := silu(1); math.Abs(float64(got-want)) > 1e-6 {
		t.Fatalf("silu(1) = %v, want %v", got, want)
	}
	wantNeg := float32(-1 / (1 + math.Exp(1)))
	if got := silu(-1); math.Abs(float64(got-wantNeg)) > 1e-6 {
		t.Fatalf("silu(-1) = %v, want %v", got, wantNeg)
	}

	s := []float32{1, 2, 3}
	softmaxInPlace(s)
	var sum float32
	for _, v := range s {
		sum += v
	}
	if math.Abs(float64(sum-1)) > 1e-6 {
		t.Fatalf("softmax sum = %v", sum)
	}
	if !(s[0] < s[1] && s[1] < s[2]) {
		t.Fatalf("softmax not increasing: %v", s)
	}
}

func TestArgmaxFirst(t *testing.T) {
	if got := argmaxFirst([]float32{0.1, 0.9, 0.9, 0.2}); got != 1 {
		t.Fatalf("argmaxFirst tie = %d, want 1", got)
	}
	if got := argmaxFirst([]float32{-3, -1, -2}); got != 1 {
		t.Fatalf("argmaxFirst = %d, want 1", got)
	}
}

func TestPositionalEncoding(t *testing.T) {
	pe := positionalEncoding(3, 4)
	if got := pe[0]; got != 0 {
		t.Fatalf("pe[0,0] = %v, want 0", got)
	}
	if got := pe[1]; math.Abs(float64(got-1)) > 1e-6 {
		t.Fatalf("pe[0,1] = %v, want 1", got)
	}
	logBase := -math.Log(10000.0) / 4.0
	div0 := math.Exp(0)
	div1 := math.Exp(2 * logBase)
	row1 := pe[4:8]
	want := []float32{
		float32(math.Sin(1 * div0)),
		float32(math.Cos(1 * div0)),
		float32(math.Sin(1 * div1)),
		float32(math.Cos(1 * div1)),
	}
	for i := range want {
		if math.Abs(float64(row1[i]-want[i])) > 1e-5 {
			t.Fatalf("pe[1,%d] = %v, want %v", i, row1[i], want[i])
		}
	}
}

func TestLoadMissingModel(t *testing.T) {
	if _, err := Load(t.TempDir()); err == nil {
		t.Fatal("Load on empty directory succeeded")
	}
	if _, err := Load("out/model-v0.1.0", WithWorkers(0)); err == nil {
		t.Fatal("Load with zero workers succeeded")
	}
}

type goldenFile struct {
	Format      string       `json:"format"`
	ModelFormat string       `json:"model_format"`
	Cases       []goldenCase `json:"cases"`
}

type goldenCase struct {
	Name      string         `json:"name"`
	Text      string         `json:"text"`
	Lang      string         `json:"lang"`
	Fmt       string         `json:"fmt"`
	Overrides []OverrideRule `json:"overrides"`
	FP32IDs   []int          `json:"fp32_ids"`
	FP32Text  string         `json:"fp32_text"`
	Int8IDs   []int          `json:"int8_ids"`
	Int8Text  string         `json:"int8_text"`
}

func TestGoldenParity(t *testing.T) {
	const (
		modelDir   = "out/model-v0.1.0"
		goldenPath = "testdata/golden.json"
	)
	if _, err := os.Stat(modelDir + "/model.safetensors"); err != nil {
		t.Skipf("model not available: %v", err)
	}
	data, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Skipf("golden fixture not available: %v", err)
	}
	var golden goldenFile
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatalf("parse %s: %v", goldenPath, err)
	}
	if golden.Format != "unig2p-go-golden-v1" {
		t.Fatalf("unexpected golden format %q", golden.Format)
	}
	model, err := Load(modelDir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close()

	for _, tc := range golden.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			ids, err := model.GenerateIDs(tc.Text, tc.Lang, tc.Fmt, tc.Overrides)
			if err != nil {
				t.Fatalf("GenerateIDs: %v", err)
			}
			if !slices.Equal(ids, tc.FP32IDs) {
				t.Errorf("GenerateIDs mismatch\n got: %v\nwant: %v", ids, tc.FP32IDs)
			}
			text, err := model.Predict(tc.Text, tc.Lang, tc.Fmt, tc.Overrides)
			if err != nil {
				t.Fatalf("Predict: %v", err)
			}
			if text != tc.FP32Text {
				t.Errorf("Predict mismatch\n got: %q\nwant: %q", text, tc.FP32Text)
			}
			if !slices.Equal(tc.FP32IDs, tc.Int8IDs) {
				t.Logf("note: golden FP32 differs from INT8 (fp32=%q int8=%q)", tc.FP32Text, tc.Int8Text)
				if slices.Equal(ids, tc.Int8IDs) {
					t.Logf("note: Go output matched INT8 instead of FP32")
				}
			}
		})
	}

	if err := model.Close(); err != nil {
		t.Errorf("Close: %v", err)
	}
	if err := model.Close(); err != nil {
		t.Errorf("second Close: %v", err)
	}
	if _, err := model.GenerateIDs("test", "ja", "kana", nil); err == nil {
		t.Error("GenerateIDs succeeded after Close")
	}
}

func TestLazyLinearInt8Forward(t *testing.T) {
	const in, out, rows = 11, 5, 3
	q := make([]int8, out*in)
	scales := make([]float32, out)
	bias := make([]float32, out)
	for o := 0; o < out; o++ {
		scales[o] = 0.25 * float32(o+1)
		bias[o] = -0.5 * float32(o)
		for i := 0; i < in; i++ {
			q[o*in+i] = int8((o*7+i*5)%19 - 9)
		}
	}
	x := make([]float32, rows*in)
	for i := range x {
		x[i] = float32((i*13)%17-8) * 0.125
	}
	l := &lazyLinear{in: in, out: out, q: q, scales: scales, b: bias}
	got := l.forwardInto(nil, x, rows, 1)
	for r := 0; r < rows; r++ {
		for o := 0; o < out; o++ {
			var sum float32
			for i := 0; i < in; i++ {
				sum += x[r*in+i] * float32(q[o*in+i])
			}
			want := bias[o] + sum*scales[o]
			if diff := math.Abs(float64(got[r*out+o] - want)); diff > 1e-5 {
				t.Fatalf("out[%d,%d] = %v, want %v (diff %v)", r, o, got[r*out+o], want, diff)
			}
		}
	}
	if l.w != nil || l.packed != nil {
		t.Fatalf("int8 lazyLinear expanded FP32 weights: w=%d packed=%v", len(l.w), l.packed != nil)
	}
}

func TestInt8ModelHeapMemory(t *testing.T) {
	const modelDir = "out/model-v0.3.0-int8"
	if _, err := os.Stat(modelDir + "/model.safetensors"); err != nil {
		t.Skipf("int8 model not available: %v", err)
	}
	runtime.GC()
	model, err := Load(modelDir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close()
	compressedExperts := 0
	for i := range model.layers {
		moe := model.layers[i].moe
		if moe == nil {
			continue
		}
		for e := range moe.eFC1 {
			if moe.eFC1[e].q == nil || moe.eFC1[e].w != nil || moe.eFC1[e].packed != nil {
				t.Fatalf("layer %d expert %d eFC1 not compact int8", i, e)
			}
			if moe.eFC2[e].q == nil || moe.eFC2[e].w != nil || moe.eFC2[e].packed != nil {
				t.Fatalf("layer %d expert %d eFC2 not compact int8", i, e)
			}
			compressedExperts++
		}
	}
	if compressedExperts == 0 {
		t.Fatal("model has no compact int8 MoE experts")
	}
	runtime.GC()
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	allocMiB := float64(ms.HeapAlloc) / (1 << 20)
	t.Logf("int8 model heap Alloc after Load: %.1f MiB (%d compact experts)", allocMiB, compressedExperts)
	if ms.HeapAlloc >= 160<<20 {
		t.Errorf("int8 model heap Alloc = %.1f MiB, want < 160 MiB", allocMiB)
	}
	runtime.KeepAlive(model)
}

func TestNarConfigSelfCondLayer2Default(t *testing.T) {
	var cfg NarConfig
	if err := json.Unmarshal([]byte(`{}`), &cfg); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if cfg.SelfCondLayer != 3 || cfg.SelfCondLayer2 != -1 {
		t.Fatalf("defaults = (%d, %d), want (3, -1)", cfg.SelfCondLayer, cfg.SelfCondLayer2)
	}
	if err := json.Unmarshal([]byte(`{"self_cond_layer2": 0}`), &cfg); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if cfg.SelfCondLayer != 3 || cfg.SelfCondLayer2 != 0 {
		t.Fatalf("explicit = (%d, %d), want (3, 0)", cfg.SelfCondLayer, cfg.SelfCondLayer2)
	}
}
