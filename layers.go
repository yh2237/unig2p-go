package unig2p

import (
	"math"

	"github.com/yh2237/gograd/tensor"
)

const layerNormEps float32 = 1e-5

type linear struct {
	w, b []float32 // w is [out, in]; b is [out] or nil
	in   int
	out  int
}

func (l *linear) forward(x []float32, rows, workers int) []float32 {
	y := make([]float32, rows*l.out)
	tensor.SGEMMOpWorkers(y, x, l.w, rows, l.out, l.in, false, true, workers)
	if l.b != nil {
		for r := 0; r < rows; r++ {
			row := y[r*l.out : (r+1)*l.out]
			for j := range row {
				row[j] += l.b[j]
			}
		}
	}
	return y
}

type normWeights struct {
	w, b []float32
}

type dwConv struct {
	w, b     []float32 // w is [channels, kernel]
	channels int
	kernel   int
}

func (c *dwConv) forward(x []float32, seq int) []float32 {
	out := make([]float32, seq*c.channels)
	pad := c.kernel / 2
	for t := 0; t < seq; t++ {
		outRow := out[t*c.channels : (t+1)*c.channels]
		for ch := 0; ch < c.channels; ch++ {
			sum := c.b[ch]
			wk := c.w[ch*c.kernel : (ch+1)*c.kernel]
			for j := 0; j < c.kernel; j++ {
				tt := t + j - pad
				if tt >= 0 && tt < seq {
					sum += x[tt*c.channels+ch] * wk[j]
				}
			}
			outRow[ch] = sum
		}
	}
	return out
}

func layerNorm(x []float32, rows, dim int, n normWeights) []float32 {
	out := make([]float32, len(x))
	invDim := float32(1) / float32(dim)
	eps := layerNormEps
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
		dst := out[r*dim : (r+1)*dim]
		for i, v := range row {
			dst[i] = (v-mean)*inv*n.w[i] + n.b[i]
		}
	}
	return out
}

func silu(v float32) float32 {
	return v / (1 + float32(math.Exp(float64(-v))))
}

func siluInPlace(x []float32) {
	for i, v := range x {
		x[i] = silu(v)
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
		e := float32(math.Exp(float64(v - mx)))
		x[i] = e
		sum += e
	}
	inv := float32(1) / sum
	for i := range x {
		x[i] *= inv
	}
}

// argmaxFirst returns the lowest index holding the maximum value.
func argmaxFirst(x []float32) int {
	best := 0
	for i := 1; i < len(x); i++ {
		if x[i] > x[best] {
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
