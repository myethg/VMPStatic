package unpack

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math/bits"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/ulikunitz/xz/lzma"
)

const lzmaPropsSize = 5

// defaultLZMAProps are VMProtect's stock LZMA properties (lc=3, lp=0, pb=2, 64 MB dict)
// used implicitly by VMP 3.9+ when PACKER_INFO[0] no longer points to a props blob.
var defaultLZMAProps = []byte{0x5D, 0x00, 0x00, 0x00, 0x04}

// PackerEntry is a single {SrcRVA, DstRVA} block entry in VMP's PACKER_INFO table.
type PackerEntry struct {
	Src uint32
	Dst uint32
}

// packerLocate holds the located legacy/v39 PACKER_INFO metadata.
type packerLocate struct {
	legacy  bool
	v39     bool
	piBase  int
	props   []byte
	entries []PackerEntry
}

// newLZMAReader wraps a raw VMProtect LZMA block (no 13-byte header, unknown size)
// in the standard 13-byte LZMA header expected by github.com/ulikunitz/xz/lzma.
func newLZMAReader(props, compressed []byte) (io.Reader, error) {
	if len(props) != lzmaPropsSize {
		return nil, fmt.Errorf("LZMA props must be %d bytes, got %d", lzmaPropsSize, len(props))
	}
	header := make([]byte, 13)
	copy(header[:5], props)
	binary.LittleEndian.PutUint64(header[5:], 0xFFFFFFFFFFFFFFFF)

	r, err := lzma.NewReader(io.MultiReader(
		bytes.NewReader(header),
		bytes.NewReader(compressed),
	))
	if err != nil {
		return nil, fmt.Errorf("failed to initialize LZMA reader: %w", err)
	}
	return r, nil
}

// DecompressLZMA decodes a raw VMProtect LZMA stream up to limit bytes.
// When props is nil or empty, VMProtect's default properties (5D 00 00 00 04) are used.
func DecompressLZMA(props, compressed []byte, limit int) ([]byte, error) {
	if len(props) == 0 {
		props = defaultLZMAProps
	}
	r, err := newLZMAReader(props, compressed)
	if err != nil {
		return nil, err
	}
	return io.ReadAll(io.LimitReader(r, int64(limit)))
}

// packedSections returns sections whose raw bytes were moved into compressed blocks
// (PointerToRawData == 0 && SizeOfRawData == 0, excluding uninitialized BSS sections).
func packedSections(img *pe.Image) []pe.Section {
	var out []pe.Section
	for _, s := range img.Sections {
		isVirtualOnly := s.SizeOfRawData == 0 && s.PointerToRawData == 0
		isNotUninit := s.Characteristics&pe.SCN_CNT_UNINIT_DATA == 0
		if isVirtualOnly && isNotUninit {
			out = append(out, s)
		}
	}
	return out
}

// packedSectionIndices returns the indices into img.Sections of virtual-only packed sections.
func packedSectionIndices(img *pe.Image) []int {
	var out []int
	for i, s := range img.Sections {
		if s.SizeOfRawData == 0 && s.PointerToRawData == 0 && s.Characteristics&pe.SCN_CNT_UNINIT_DATA == 0 {
			out = append(out, i)
		}
	}
	return out
}

// locatePackerInfo tries legacy plaintext PACKER_INFO (VMP 2.x-3.8) first,
// then the rol7-obfuscated VMP 3.9-3.10 PACKER_INFO layout.
func locatePackerInfo(img *pe.Image, dests []pe.Section) (packerLocate, error) {
	var loc packerLocate
	if len(dests) == 0 || len(img.Raw) == 0 {
		return loc, fmt.Errorf("no packed destination sections")
	}

	piBase, props, legacy := findPackerInfoLegacy(img, dests)
	if legacy {
		loc.legacy = true
		loc.piBase = piBase
		loc.props = props
		for i := range dests {
			entryOff := piBase + i*8
			if entryOff+8 > len(img.Raw) {
				return loc, fmt.Errorf("PACKER_INFO[%d] is out of file bounds", i)
			}
			loc.entries = append(loc.entries, PackerEntry{
				Src: binary.LittleEndian.Uint32(img.Raw[entryOff:]),
				Dst: binary.LittleEndian.Uint32(img.Raw[entryOff+4:]),
			})
		}
		return loc, nil
	}

	piBase, entries, found := findPackerInfoV39(img, dests)
	if !found {
		return loc, fmt.Errorf("could not locate legacy or v3.9 PACKER_INFO in packed PE")
	}
	loc.v39 = true
	loc.piBase = piBase
	loc.entries = entries
	loc.props = defaultLZMAProps
	return loc, nil
}

// findPackerInfoLegacy matches the VMP 2.x-3.8 table of 8-byte {Src, Dst} entries
// by anchoring on destination RVAs matching the packed sections' virtual addresses.
// PACKER_INFO[0] (8 bytes before matchIdx) points at the 5 LZMA property bytes.
func findPackerInfoLegacy(img *pe.Image, dests []pe.Section) (int, []byte, bool) {
	var rvaPattern []byte
	for _, s := range dests {
		rvaPattern = append(rvaPattern, 0xFF, 0xFF, 0xFF, 0xFF)
		var vaBytes [4]byte
		binary.LittleEndian.PutUint32(vaBytes[:], s.VirtualAddress)
		rvaPattern = append(rvaPattern, vaBytes[:]...)
	}

	matchIdx := findPattern(img.Raw, rvaPattern)
	if matchIdx < 8 {
		return 0, nil, false
	}

	propsRVA := binary.LittleEndian.Uint32(img.Raw[matchIdx-8:])
	propsRawOff, ok := img.RVAToOffset(propsRVA)
	if !ok || int(propsRawOff)+lzmaPropsSize > len(img.Raw) {
		return 0, nil, false
	}
	props := make([]byte, lzmaPropsSize)
	copy(props, img.Raw[propsRawOff:propsRawOff+lzmaPropsSize])
	return matchIdx, props, true
}

// findPackerInfoV39 locates the VMP 3.9-3.10 PACKER_INFO table where each entry is
// 8 bytes {SrcRVA (plaintext), DstRVA ^ rol32(key, 7*k)} and SrcRVA points to a raw
// LZMA stream (starting with the range coder init byte 0x00).
func findPackerInfoV39(img *pe.Image, dests []pe.Section) (int, []PackerEntry, bool) {
	data := img.Raw
	n := len(dests)

	if n < 2 {
		return 0, nil, false
	}

	isDest := make(map[uint32]bool, n)
	for _, s := range dests {
		isDest[s.VirtualAddress] = true
	}

	blockOffset := func(entryOff int) (uint32, bool) {
		if entryOff+8 > len(data) {
			return 0, false
		}
		raw, ok := img.RVAToOffset(binary.LittleEndian.Uint32(data[entryOff:]))
		if !ok || int(raw) >= len(data) {
			return 0, false
		}
		if data[raw] != 0 {
			return 0, false
		}
		return raw, true
	}

	for i := 0; i+8*n <= len(data); i++ {
		plausible := true
		for k := 0; k < n && plausible; k++ {
			_, plausible = blockOffset(i + k*8)
		}
		if !plausible {
			continue
		}

		stored := binary.LittleEndian.Uint32(data[i+4:])
		for _, seed := range dests {
			key := stored ^ seed.VirtualAddress

			entries := make([]PackerEntry, 0, n)
			seen := make(map[uint32]bool, n)
			for k := 0; k < n; k++ {
				dst := binary.LittleEndian.Uint32(data[i+k*8+4:]) ^ bits.RotateLeft32(key, (7*k)&31)
				if !isDest[dst] || seen[dst] {
					break
				}
				seen[dst] = true
				entries = append(entries, PackerEntry{
					Src: binary.LittleEndian.Uint32(data[i+k*8:]),
					Dst: dst,
				})
			}
			if len(entries) != n {
				continue
			}

			// Verify entry 0 actually decodes cleanly with stock LZMA properties.
			raw, _ := blockOffset(i)
			r, err := newLZMAReader(defaultLZMAProps, data[raw:])
			if err != nil {
				continue
			}
			var probe [64]byte
			if _, err := io.ReadAtLeast(r, probe[:], 1); err != nil {
				continue
			}
			return i, entries, true
		}
	}

	return 0, nil, false
}

// unpackLegacyOrV39 statically decompresses all blocks described by loc directly into
// a cloned *pe.Image's flat Mem buffer without emulating EP.
func unpackLegacyOrV39(img *pe.Image, loc packerLocate, vmpInfo pe.VMPSectionInfo, det DetectResult, verbose bool) (*Result, error) {
	out := img.Clone()

	var decompSecs []int
	seenSec := make(map[int]bool)

	for i, entry := range loc.entries {
		compRawOff, ok := img.RVAToOffset(entry.Src)
		if !ok || int(compRawOff) >= len(img.Raw) {
			return nil, fmt.Errorf("block %d: failed to resolve compressed data RVA 0x%X", i, entry.Src)
		}
		if int(entry.Dst) >= len(out.Mem) {
			return nil, fmt.Errorf("block %d: destination RVA 0x%X is outside image", i, entry.Dst)
		}

		secIdx := out.SectionOfRVA(entry.Dst)
		limit := len(out.Mem) - int(entry.Dst)
		if secIdx >= 0 {
			sec := out.Sections[secIdx]
			secEnd := sec.VirtualAddress + maxU32(sec.VirtualSize, sec.SizeOfRawData)
			if secEnd > entry.Dst && int(secEnd) <= len(out.Mem) {
				secLimit := int(secEnd - entry.Dst)
				// Allow decompression up to section-aligned end in case VirtualSize < aligned size.
				alignedEnd := out.AlignUp(secEnd, out.SectionAlign)
				if int(alignedEnd) <= len(out.Mem) && int(alignedEnd-entry.Dst) > secLimit {
					secLimit = int(alignedEnd - entry.Dst)
				}
				if secLimit < limit {
					limit = secLimit
				}
			}
		}

		decompressed, err := DecompressLZMA(loc.props, img.Raw[compRawOff:], limit)
		if err != nil {
			return nil, fmt.Errorf("block %d: LZMA decompression failed: %w", i, err)
		}
		copy(out.Mem[entry.Dst:], decompressed)

		if secIdx >= 0 && !seenSec[secIdx] {
			seenSec[secIdx] = true
			decompSecs = append(decompSecs, secIdx)
			if out.Sections[secIdx].VirtualSize < uint32(len(decompressed)) {
				out.Sections[secIdx].VirtualSize = uint32(len(decompressed))
			}
			// Clear UNINIT_DATA if initialized bytes were decompressed into this section.
			if len(decompressed) > 0 {
				out.Sections[secIdx].Characteristics &^= pe.SCN_CNT_UNINIT_DATA
			}
		}

		if verbose {
			secName := "?"
			if secIdx >= 0 {
				secName = out.Sections[secIdx].Name
			}
			fmt.Printf("[unpack] Block %d (%s): SrcRVA=0x%08X DstRVA=0x%08X DecompressedSize=%d\n",
				i, secName, entry.Src, entry.Dst, len(decompressed))
		}
	}

	method := "v39"
	ver := det.Version
	if loc.legacy {
		method = "legacy"
		if ver == "" || ver == "1.X-3.XX" || ver == "2.XX-3.XX" {
			ver = "3.x"
		}
	} else {
		if versionNeedsLayoutRefine(ver) {
			if v310 := detectVMP310(img); v310.Detected {
				ver = v310.Version
			} else {
				ver = "3.9-3.10"
			}
		}
	}

	return &Result{
		Image:      out,
		VMPInfo:    vmpInfo,
		Version:    ver,
		WasPacked:  true,
		Method:     method,
		OEP:        0, // legacy static decompression does not emulate EP to recover OEP
		WinEnv:     nil,
		DecompSecs: decompSecs,
	}, nil
}

func maxU32(a, b uint32) uint32 {
	if a > b {
		return a
	}
	return b
}
