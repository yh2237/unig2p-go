package unig2p

import (
	"encoding/json"
	"fmt"
	"golang.org/x/text/unicode/norm"
	"os"
	"path/filepath"
)

// ModelFormatV1 is the model.json format identifier.
const ModelFormatV1 = "unig2p-go-model-v1"

// OverrideRule maps a surface form to its reading.
type OverrideRule struct {
	Surface string `json:"surface"`
	Reading string `json:"reading"`
}

// NarConfig mirrors unig2p_train.nar_model.NarConfig.
type NarConfig struct {
	EncVocab       int     `json:"enc_vocab"`
	DecVocab       int     `json:"dec_vocab"`
	MaxLen         int     `json:"max_len"`
	DModel         int     `json:"d_model"`
	NHeads         int     `json:"n_heads"`
	NLayers        int     `json:"n_layers"`
	NExperts       int     `json:"n_experts"`
	DExpert        int     `json:"d_expert"`
	DShared        int     `json:"d_shared"`
	Upsample       int     `json:"upsample"`
	DRefiner       int     `json:"d_refiner"`
	NRefiner       int     `json:"n_refiner"`
	Dropout        float64 `json:"dropout"`
	MoeEvery       int     `json:"moe_every"`
	SelfCondCTC    bool    `json:"self_cond_ctc"`
	SelfCondLayer  int     `json:"self_cond_layer"`
	SelfCondLayer2 int     `json:"self_cond_layer2"`
}

// UnmarshalJSON applies the Python NarConfig defaults (self_cond_layer=3,
// self_cond_layer2=-1) before decoding, while preserving explicit zero values.
func (n *NarConfig) UnmarshalJSON(data []byte) error {
	type plain NarConfig
	v := plain{SelfCondLayer: 3, SelfCondLayer2: -1}
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	*n = NarConfig(v)
	return nil
}

// EncoderSpec describes the source-slot encoder vocabulary.
type EncoderSpec struct {
	VocabSize    int            `json:"vocab_size"`
	ByteOffset   int            `json:"byte_offset"`
	BytesPerChar int            `json:"bytes_per_char"`
	MaxLen       int            `json:"max_len"`
	Special      map[string]int `json:"special"`
	Langs        map[string]int `json:"langs"`
	Formats      map[string]int `json:"formats"`

	PadID      int `json:"-"`
	BOSID      int `json:"-"`
	EOSID      int `json:"-"`
	OvrStartID int `json:"-"`
	OvrSepID   int `json:"-"`
	OvrEndID   int `json:"-"`
}

// DecoderSpec describes the target-token decoder vocabulary.
type DecoderSpec struct {
	VocabSize          int            `json:"vocab_size"`
	ByteFallbackOffset int            `json:"byte_fallback_offset"`
	MaxLen             int            `json:"max_len"`
	Special            map[string]int `json:"special"`
	IDToToken          []string       `json:"id_to_token"`

	PadID int `json:"-"`
	BOSID int `json:"-"`
	EOSID int `json:"-"`
	UNKID int `json:"-"`
}

// Spec mirrors unig2p.spec.
type Spec struct {
	Version       string      `json:"version"`
	Normalization string      `json:"normalization"`
	Encoder       EncoderSpec `json:"encoder"`
	Decoder       DecoderSpec `json:"decoder"`
}

// ModelMeta mirrors unig2p.meta and keeps the raw keys for presence checks.
type ModelMeta struct {
	Arch         string
	DecLayers    int
	NHeads       int
	HeadDim      int
	InlineCopyID *int
	NarConfig    NarConfig
	Raw          map[string]json.RawMessage
}

// UnmarshalJSON decodes known metadata fields and preserves the raw key set.
func (m *ModelMeta) UnmarshalJSON(data []byte) error {
	var fields struct {
		Arch         string    `json:"arch"`
		DecLayers    int       `json:"dec_layers"`
		NHeads       int       `json:"n_heads"`
		HeadDim      int       `json:"head_dim"`
		InlineCopyID *int      `json:"inline_copy_id"`
		NarConfig    NarConfig `json:"nar_config"`
	}
	if err := json.Unmarshal(data, &fields); err != nil {
		return err
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	m.Arch = fields.Arch
	m.DecLayers = fields.DecLayers
	m.NHeads = fields.NHeads
	m.HeadDim = fields.HeadDim
	m.InlineCopyID = fields.InlineCopyID
	m.NarConfig = fields.NarConfig
	m.Raw = raw
	return nil
}

// HasInlineCopyID reports whether the metadata contains "inline_copy_id".
func (m ModelMeta) HasInlineCopyID() bool {
	if _, ok := m.Raw["inline_copy_id"]; ok {
		return true
	}
	return m.InlineCopyID != nil
}

// ModelConfig is the complete contents of model.json.
type ModelConfig struct {
	Format string    `json:"format"`
	Spec   Spec      `json:"spec"`
	Meta   ModelMeta `json:"meta"`
}

// LoadConfig reads and validates dir/model.json.
func LoadConfig(dir string) (ModelConfig, error) {
	path := filepath.Join(dir, "model.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return ModelConfig{}, fmt.Errorf("unig2p: read model config: %w", err)
	}
	var cfg ModelConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return ModelConfig{}, fmt.Errorf("unig2p: parse %s: %w", path, err)
	}
	if cfg.Format != ModelFormatV1 {
		return ModelConfig{}, fmt.Errorf("unig2p: unsupported model format %q (want %q)", cfg.Format, ModelFormatV1)
	}
	if err := cfg.validate(); err != nil {
		return ModelConfig{}, fmt.Errorf("unig2p: invalid config in %s: %w", path, err)
	}
	return cfg, nil
}

func (c *ModelConfig) validate() error {
	switch c.Spec.Normalization {
	case "":
		c.Spec.Normalization = "NFC"
	case "NFC", "NFD", "NFKC", "NFKD":
	default:
		return fmt.Errorf("unsupported normalization %q", c.Spec.Normalization)
	}

	enc := &c.Spec.Encoder
	if enc.BytesPerChar <= 0 {
		return fmt.Errorf("encoder bytes_per_char must be positive, got %d", enc.BytesPerChar)
	}
	if enc.BytesPerChar > 4 {
		return fmt.Errorf("encoder bytes_per_char must be at most 4, got %d", enc.BytesPerChar)
	}
	if enc.MaxLen <= 0 {
		return fmt.Errorf("encoder max_len must be positive, got %d", enc.MaxLen)
	}
	if enc.ByteOffset < 0 {
		return fmt.Errorf("encoder byte_offset must be non-negative, got %d", enc.ByteOffset)
	}
	if enc.Langs == nil {
		return fmt.Errorf("encoder langs map is missing")
	}
	if enc.Formats == nil {
		return fmt.Errorf("encoder formats map is missing")
	}
	if enc.Special == nil {
		return fmt.Errorf("encoder special map is missing")
	}
	specials := []struct {
		name string
		dst  *int
	}{
		{"<pad>", &enc.PadID},
		{"<bos>", &enc.BOSID},
		{"<eos>", &enc.EOSID},
		{"<ovr_start>", &enc.OvrStartID},
		{"<ovr_sep>", &enc.OvrSepID},
		{"<ovr_end>", &enc.OvrEndID},
	}
	for _, s := range specials {
		id, err := specialID(enc.Special, s.name)
		if err != nil {
			return fmt.Errorf("encoder: %w", err)
		}
		*s.dst = id
	}

	dec := &c.Spec.Decoder
	if dec.ByteFallbackOffset <= 0 {
		return fmt.Errorf("decoder byte_fallback_offset must be positive, got %d", dec.ByteFallbackOffset)
	}
	if dec.MaxLen <= 0 {
		return fmt.Errorf("decoder max_len must be positive, got %d", dec.MaxLen)
	}
	if len(dec.IDToToken) == 0 {
		return fmt.Errorf("decoder id_to_token is empty")
	}
	if dec.Special == nil {
		return fmt.Errorf("decoder special map is missing")
	}
	decSpecials := []struct {
		name string
		dst  *int
	}{
		{"<pad>", &dec.PadID},
		{"<bos>", &dec.BOSID},
		{"<eos>", &dec.EOSID},
		{"<unk>", &dec.UNKID},
	}
	for _, s := range decSpecials {
		id, err := specialID(dec.Special, s.name)
		if err != nil {
			return fmt.Errorf("decoder: %w", err)
		}
		if id >= dec.VocabSize {
			return fmt.Errorf("decoder special token %q id %d is outside vocab size %d", s.name, id, dec.VocabSize)
		}
		*s.dst = id
	}
	for _, group := range []struct {
		name string
		ids  map[string]int
	}{
		{"encoder special", enc.Special},
		{"encoder langs", enc.Langs},
		{"encoder formats", enc.Formats},
	} {
		for name, id := range group.ids {
			if id < 0 || id >= enc.VocabSize {
				return fmt.Errorf("%s %q id %d is outside vocab size %d", group.name, name, id, enc.VocabSize)
			}
		}
	}
	if enc.ByteOffset+256 > enc.VocabSize {
		return fmt.Errorf("encoder byte vocabulary exceeds vocab_size %d", enc.VocabSize)
	}
	if dec.ByteFallbackOffset+256 > dec.VocabSize {
		return fmt.Errorf("decoder byte fallback vocabulary exceeds vocab_size %d", dec.VocabSize)
	}

	nar := c.Meta.NarConfig
	if enc.MaxLen != nar.MaxLen {
		return fmt.Errorf("encoder max_len %d does not match nar_config.max_len %d", enc.MaxLen, nar.MaxLen)
	}
	if enc.VocabSize != nar.EncVocab {
		return fmt.Errorf("encoder vocab_size %d does not match nar_config.enc_vocab %d", enc.VocabSize, nar.EncVocab)
	}
	if dec.VocabSize != nar.DecVocab {
		return fmt.Errorf("decoder vocab_size %d does not match nar_config.dec_vocab %d", dec.VocabSize, nar.DecVocab)
	}
	return nil
}

func specialID(m map[string]int, name string) (int, error) {
	id, ok := m[name]
	if !ok {
		return 0, fmt.Errorf("missing special token %q", name)
	}
	if id < 0 {
		return 0, fmt.Errorf("special token %q has negative id %d", name, id)
	}
	return id, nil
}

func (c ModelConfig) normalize(s string) string {
	switch c.Spec.Normalization {
	case "NFD":
		return norm.NFD.String(s)
	case "NFKC":
		return norm.NFKC.String(s)
	case "NFKD":
		return norm.NFKD.String(s)
	default:
		return norm.NFC.String(s)
	}
}
