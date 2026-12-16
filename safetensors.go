package unig2p

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"sort"
)

const safeTensorHeaderLimit = 16 << 20

type safeTensorHeader struct {
	DType       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

type safeTensorsFile struct {
	file     *os.File
	dataBase int64
	entries  map[string]safeTensorHeader
	metadata map[string]string
}

func openSafeTensors(path string) (*safeTensorsFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	closeOnError := func(err error) (*safeTensorsFile, error) {
		_ = f.Close()
		return nil, err
	}
	stat, err := f.Stat()
	if err != nil {
		return closeOnError(err)
	}
	if stat.Size() < 8 {
		return closeOnError(fmt.Errorf("unig2p: short safetensors file"))
	}
	var prefix [8]byte
	if _, err := io.ReadFull(f, prefix[:]); err != nil {
		return closeOnError(err)
	}
	hlen := binary.LittleEndian.Uint64(prefix[:])
	if hlen > safeTensorHeaderLimit || hlen > uint64(stat.Size()-8) {
		return closeOnError(fmt.Errorf("unig2p: invalid safetensors header length"))
	}
	headerBytes := make([]byte, int(hlen))
	if _, err := io.ReadFull(f, headerBytes); err != nil {
		return closeOnError(err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(headerBytes, &raw); err != nil {
		return closeOnError(fmt.Errorf("unig2p: parse safetensors header: %w", err))
	}
	metadata := map[string]string{}
	if value, ok := raw["__metadata__"]; ok {
		if err := json.Unmarshal(value, &metadata); err != nil {
			return closeOnError(fmt.Errorf("unig2p: invalid safetensors metadata: %w", err))
		}
		delete(raw, "__metadata__")
	}
	dataSize := stat.Size() - 8 - int64(hlen)
	entries := make(map[string]safeTensorHeader, len(raw))
	type span struct{ start, end int64 }
	spans := make([]span, 0, len(raw))
	for name, value := range raw {
		var h safeTensorHeader
		if err := json.Unmarshal(value, &h); err != nil {
			return closeOnError(fmt.Errorf("unig2p: safetensors entry %s: %w", name, err))
		}
		elemBytes := safeDTypeBytes(h.DType)
		if elemBytes == 0 {
			return closeOnError(fmt.Errorf("unig2p: unsupported safetensors dtype %q for %s", h.DType, name))
		}
		count, err := safeNumel(h.Shape)
		if err != nil {
			return closeOnError(fmt.Errorf("unig2p: invalid safetensors shape for %s: %w", name, err))
		}
		if int64(count) > math.MaxInt64/int64(elemBytes) {
			return closeOnError(fmt.Errorf("unig2p: oversized safetensors tensor %s", name))
		}
		wantBytes := int64(count) * int64(elemBytes)
		start, end := h.DataOffsets[0], h.DataOffsets[1]
		if start < 0 || end < start || end > dataSize || end-start != wantBytes {
			return closeOnError(fmt.Errorf("unig2p: invalid safetensors offsets for %s", name))
		}
		if end > start {
			spans = append(spans, span{start, end})
		}
		entries[name] = h
	}
	sort.Slice(spans, func(i, j int) bool { return spans[i].start < spans[j].start })
	for i := 1; i < len(spans); i++ {
		if spans[i].start < spans[i-1].end {
			return closeOnError(fmt.Errorf("unig2p: overlapping safetensors tensor ranges"))
		}
	}
	return &safeTensorsFile{
		file:     f,
		dataBase: 8 + int64(hlen),
		entries:  entries,
		metadata: metadata,
	}, nil
}

func (s *safeTensorsFile) close() error {
	if s == nil || s.file == nil {
		return nil
	}
	return s.file.Close()
}

func (s *safeTensorsFile) names() []string {
	names := make([]string, 0, len(s.entries))
	for name := range s.entries {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func safeDTypeBytes(dtype string) int {
	switch dtype {
	case "F32":
		return 4
	case "F16", "BF16":
		return 2
	case "I8", "U8":
		return 1
	default:
		return 0
	}
}

func safeNumel(shape []int) (int, error) {
	count := 1
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("negative dimension %d", d)
		}
		if d == 0 {
			return 0, nil
		}
		if d > math.MaxInt/count {
			return 0, fmt.Errorf("oversized shape %v", shape)
		}
		count *= d
	}
	return count, nil
}

func (s *safeTensorsFile) readRaw(h safeTensorHeader) ([]byte, error) {
	size := h.DataOffsets[1] - h.DataOffsets[0]
	buf := make([]byte, size)
	if size == 0 {
		return buf, nil
	}
	n, err := s.file.ReadAt(buf, s.dataBase+h.DataOffsets[0])
	if err != nil && !(err == io.EOF && n == len(buf)) {
		return nil, err
	}
	if n != len(buf) {
		return nil, io.ErrUnexpectedEOF
	}
	return buf, nil
}

func (s *safeTensorsFile) readFloat(name string) ([]float32, []int, error) {
	h, ok := s.entries[name]
	if !ok {
		return nil, nil, fmt.Errorf("missing tensor %s", name)
	}
	shape := slices.Clone(h.Shape)
	count, err := safeNumel(shape)
	if err != nil {
		return nil, nil, err
	}
	raw, err := s.readRaw(h)
	if err != nil {
		return nil, nil, err
	}
	values := make([]float32, count)
	switch h.DType {
	case "F32":
		for i := range values {
			values[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
	case "F16":
		for i := range values {
			values[i] = float16ToFloat32(binary.LittleEndian.Uint16(raw[i*2:]))
		}
	case "BF16":
		for i := range values {
			values[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[i*2:])) << 16)
		}
	default:
		return nil, nil, fmt.Errorf("tensor %s has non-float dtype %s", name, h.DType)
	}
	return values, shape, nil
}

func (s *safeTensorsFile) readInt8(name string) ([]int8, []int, error) {
	h, ok := s.entries[name]
	if !ok {
		return nil, nil, fmt.Errorf("missing tensor %s", name)
	}
	if h.DType != "I8" {
		return nil, nil, fmt.Errorf("tensor %s has dtype %s, want I8", name, h.DType)
	}
	shape := slices.Clone(h.Shape)
	raw, err := s.readRaw(h)
	if err != nil {
		return nil, nil, err
	}
	values := make([]int8, len(raw))
	for i, b := range raw {
		values[i] = int8(b)
	}
	return values, shape, nil
}

func float16ToFloat32(bits uint16) float32 {
	sign := uint32(bits>>15) << 31
	exp := uint32((bits >> 10) & 0x1f)
	frac := uint32(bits & 0x3ff)
	switch exp {
	case 0:
		if frac == 0 {
			return math.Float32frombits(sign)
		}
		e := int32(-14)
		for (frac & 0x400) == 0 {
			frac <<= 1
			e--
		}
		frac &= 0x3ff
		return math.Float32frombits(sign | uint32(e+127)<<23 | frac<<13)
	case 0x1f:
		if frac == 0 {
			return math.Float32frombits(sign | 0x7f800000)
		}
		return math.Float32frombits(sign | 0x7fc00000 | frac<<13)
	default:
		return math.Float32frombits(sign | (exp+112)<<23 | frac<<13)
	}
}
