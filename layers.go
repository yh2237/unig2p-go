package unig2p

import (
	"math"
	"sync"

	"github.com/yh2237/gograd/tensor"
)

const layerNormEps float32 = 1e-5

type linear struct {
	packed *tensor.PackedB
	b      []float32
	in     int
	out    int
}

type lazyLinear struct {
	once   sync.Once
	w      []float32
	q      []int8
	scales []float32
	packed *tensor.PackedB
	b      []float32
	in     int
	out    int
}

func effectiveWorkers(rows, out, in, workers int) int {
	if workers <= 1 {
		return 1
	}
	ops := rows * out * in
	if ops < 262144 || rows <= 4 {
		return 1
	}
	return workers
}

func addBias(y, b []float32, rows, out int) {
	if b == nil {
		return
	}
	for r := 0; r < rows; r++ {
		row := y[r*out : (r+1)*out]
		for j, bv := range b {
			row[j] += bv
		}
	}
}

func (l *linear) forwardInto(dst, x []float32, rows, workers int) []float32 {
	n := rows * l.out
	if cap(dst) < n {
		dst = make([]float32, n)
	} else {
		dst = dst[:n]
	}
	tensor.SGEMMPacked(dst, x, l.packed, rows, effectiveWorkers(rows, l.out, l.in, workers))
	addBias(dst, l.b, rows, l.out)
	return dst
}

func (l *lazyLinear) ensurePacked() *tensor.PackedB {
	l.once.Do(func() {
		l.packed = tensor.PackB(l.w, l.out, l.in, true)
		l.w = nil
	})
	return l.packed
}

func dotInt8F32(x []float32, q []int8) float32 {
	var s0, s1, s2, s3, s4, s5, s6, s7 float32
	n := len(x)
	i := 0
	for ; i+7 < n; i += 8 {
		s0 += x[i] * float32(q[i])
		s1 += x[i+1] * float32(q[i+1])
		s2 += x[i+2] * float32(q[i+2])
		s3 += x[i+3] * float32(q[i+3])
		s4 += x[i+4] * float32(q[i+4])
		s5 += x[i+5] * float32(q[i+5])
		s6 += x[i+6] * float32(q[i+6])
		s7 += x[i+7] * float32(q[i+7])
	}
	sum := ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
	for ; i < n; i++ {
		sum += x[i] * float32(q[i])
	}
	return sum
}

func (l *lazyLinear) forwardInt8Into(dst, x []float32, rows int) []float32 {
	return l.forwardInt8Workers(dst, x, rows, 1)
}

func (l *lazyLinear) forwardInt8Workers(dst, x []float32, rows, workers int) []float32 {
	n := rows * l.out
	if cap(dst) < n {
		dst = make([]float32, n)
	} else {
		dst = dst[:n]
	}
	in, out := l.in, l.out
	q := l.q
	scales := l.scales
	b := l.b
	computeRange := func(r, oStart, oEnd int) {
		xRow := x[r*in : (r+1)*in]
		dstRow := dst[r*out : (r+1)*out]
		for o := oStart; o < oEnd; o++ {
			v := dotInt8F32(xRow, q[o*in:(o+1)*in]) * scales[o]
			if b != nil {
				v += b[o]
			}
			dstRow[o] = v
		}
	}
	nw := effectiveWorkers(rows, out, in, workers)
	if nw <= 1 {
		for r := 0; r < rows; r++ {
			computeRange(r, 0, out)
		}
		return dst
	}
	var wg sync.WaitGroup
	wg.Add(nw)
	for w := 0; w < nw; w++ {
		oStart := out * w / nw
		oEnd := out * (w + 1) / nw
		go func() {
			defer wg.Done()
			for r := 0; r < rows; r++ {
				computeRange(r, oStart, oEnd)
			}
		}()
	}
	wg.Wait()
	return dst
}

func (l *lazyLinear) forwardInto(dst, x []float32, rows, workers int) []float32 {
	if l.q != nil {
		return l.forwardInt8Workers(dst, x, rows, workers)
	}
	n := rows * l.out
	if cap(dst) < n {
		dst = make([]float32, n)
	} else {
		dst = dst[:n]
	}
	packed := l.ensurePacked()
	tensor.SGEMMPacked(dst, x, packed, rows, effectiveWorkers(rows, l.out, l.in, workers))
	addBias(dst, l.b, rows, l.out)
	return dst
}

type normWeights struct {
	w, b []float32
}

type dwConv struct {
	wT       []float32 // [kernel, channels]
	b        []float32
	channels int
	kernel   int
}

func makeDWConv(w, b []float32, channels, kernel int) dwConv {
	wT := make([]float32, kernel*channels)
	for ch := 0; ch < channels; ch++ {
		for k := 0; k < kernel; k++ {
			wT[k*channels+ch] = w[ch*kernel+k]
		}
	}
	return dwConv{wT: wT, b: b, channels: channels, kernel: kernel}
}

func (c *dwConv) forwardInto(dst, x []float32, seq int) []float32 {
	ch := c.channels
	n := seq * ch
	if cap(dst) < n {
		dst = make([]float32, n)
	} else {
		dst = dst[:n]
	}
	pad := c.kernel / 2
	b := c.b
	wT := c.wT

	for t := 0; t < seq; t++ {
		outRow := dst[t*ch : (t+1)*ch]
		copy(outRow, b)
		if t >= pad && t < seq-pad {
			for k := 0; k < c.kernel; k++ {
				xr := x[(t+k-pad)*ch : (t+k-pad+1)*ch]
				wk := wT[k*ch : (k+1)*ch]
				for i := 0; i < ch; i++ {
					outRow[i] += xr[i] * wk[i]
				}
			}
			continue
		}
		for k := 0; k < c.kernel; k++ {
			tt := t + k - pad
			if tt < 0 || tt >= seq {
				continue
			}
			xr := x[tt*ch : (tt+1)*ch]
			wk := wT[k*ch : (k+1)*ch]
			for i := 0; i < ch; i++ {
				outRow[i] += xr[i] * wk[i]
			}
		}
	}
	return dst
}

func layerNormInto(dst, x []float32, rows, dim int, nw normWeights) []float32 {
	n := rows * dim
	if cap(dst) < n {
		dst = make([]float32, n)
	} else {
		dst = dst[:n]
	}
	invDim := float32(1) / float32(dim)
	eps := layerNormEps
	w := nw.w
	b := nw.b
	for r := 0; r < rows; r++ {
		row := x[r*dim : (r+1)*dim]
		var sum float32
		for _, v := range row {
			sum += v
		}
		mean := sum * invDim
		var sq float32
		for _, v := range row {
			d := v - mean
			sq += d * d
		}
		inv := float32(1 / math.Sqrt(float64(sq*invDim+eps)))
		outRow := dst[r*dim : (r+1)*dim]
		for i, v := range row {
			outRow[i] = (v-mean)*inv*w[i] + b[i]
		}
	}
	return dst
}

func fastExpf(x float32) float32 {
	const (
		invLn2 = float32(1.4426950408889634)
		ln2Hi  = float32(0.693359375)
		ln2Lo  = float32(-2.12194440e-4)
	)
	if x > 88.3762626647949 {
		return float32(math.Inf(1))
	}
	if x < -88.3762626647949 {
		return 0
	}
	z := x * invLn2
	var ki int32
	if z >= 0 {
		ki = int32(z + 0.5)
	} else {
		ki = int32(z - 0.5)
	}
	fx := float32(ki)
	r := x - fx*ln2Hi - fx*ln2Lo
	p := float32(1.9875691500e-4)
	p = p*r + 1.3981999507e-3
	p = p*r + 8.3334519073e-3
	p = p*r + 4.1665795894e-2
	p = p*r + 1.6666665459e-1
	p = p*r + 5.0000001201e-1
	p = p*r*r + r + 1.0
	bits := uint32(ki+127) << 23
	return p * math.Float32frombits(bits)
}

func silu(v float32) float32 {
	return v / (1 + fastExpf(-v))
}

func siluInPlace(x []float32) {
	for i, v := range x {
		x[i] = v / (1 + fastExpf(-v))
	}
}

func softmaxInPlace(x []float32) {
	if len(x) == 0 {
		return
	}
	mx := x[0]
	for _, v := range x[1:] {
		if v > mx {
			mx = v
		}
	}
	var sum float32
	for i, v := range x {
		e := fastExpf(v - mx)
		x[i] = e
		sum += e
	}
	inv := float32(1) / sum
	for i := range x {
		x[i] *= inv
	}
}

func dot4(a, b []float32) float32 {
	var s0, s1, s2, s3 float32
	n := len(a)
	i := 0
	for ; i+3 < n; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	sum := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

func axpy4(dst, src []float32, a float32) {
	n := len(dst)
	i := 0
	for ; i+3 < n; i += 4 {
		dst[i] += a * src[i]
		dst[i+1] += a * src[i+1]
		dst[i+2] += a * src[i+2]
		dst[i+3] += a * src[i+3]
	}
	for ; i < n; i++ {
		dst[i] += a * src[i]
	}
}

func argmaxFirst(x []float32) int {
	best := 0
	bestVal := x[0]
	for i := 1; i < len(x); i++ {
		if x[i] > bestVal {
			bestVal = x[i]
			best = i
		}
	}
	return best
}

func positionalEncoding(maxLen, dim int) []float32 {
	pe := make([]float32, maxLen*dim)
	logBase := -math.Log(10000.0) / float64(dim)
	for pos := 0; pos < maxLen; pos++ {
		row := pe[pos*dim : (pos+1)*dim]
		for d := 0; d < dim; d += 2 {
			div := math.Exp(float64(d/2) * 2 * logBase)
			angle := float64(pos) * div
			row[d] = float32(math.Sin(angle))
			if d+1 < dim {
				row[d+1] = float32(math.Cos(angle))
			}
		}
	}
	return pe
}

type inferScratch struct {
	e           []float32
	x           []float32
	y           []float32
	qkv         []float32
	attOut      []float32
	score       []float32
	c1          []float32
	c2          []float32
	proj        []float32
	ffnH        []float32
	ffnOut      []float32
	routerOut   []float32
	sharedH     []float32
	sharedOut   []float32
	xe          []float32
	he          []float32
	ye          []float32
	topIdx      []int
	topW        []float32
	groups      [][]int
	u           []float32
	refY        []float32
	refC        []float32
	refP        []float32
	refH        []float32
	logits      []float32
	interX      []float32
	interU      []float32
	interLogits []float32
	interProbs  []float32
	interCond   []float32
}

var scratchPool = sync.Pool{
	New: func() any { return &inferScratch{} },
}

func ensureF32(s []float32, n int) []float32 {
	if cap(s) < n {
		return make([]float32, n)
	}
	return s[:n]
}

func ensureInt(s []int, n int) []int {
	if cap(s) < n {
		return make([]int, n)
	}
	return s[:n]
}
