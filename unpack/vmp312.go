package unpack

import (
	"encoding/binary"
	"fmt"
	"math/bits"
	"sort"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/x86"
)

const DefaultMaxEPSteps uint64 = 3_000_000_000

// ARXState implements VMProtect 3.12's 3-round ARX 32-bit word stream cipher
// used to encrypt PACKER_INFO, IMPORT_INFO, IAT_COPY_INFO, and section tables.
type ARXState struct {
	A uint32
	B uint32
}

// Next advances the ARX state by one 32-bit word and returns the next keystream dword.
func (s *ARXState) Next() uint32 {
	a, b := s.A, s.B
	c := a + b
	d := c + (c ^ bits.RotateLeft32(a, 5))
	e := d + (d ^ bits.RotateLeft32(c, 13))
	bNext := b + e
	aNext := a + (e ^ bits.RotateLeft32(d, 17))
	s.A = aNext
	s.B = bNext
	return aNext ^ bNext
}

// DecryptDwords XORs src little-endian words (or slice of uint32) in sequence
// against the ARX keystream, returning a newly allocated slice of plaintext dwords.
func (s *ARXState) DecryptDwords(enc []uint32) []uint32 {
	out := make([]uint32, len(enc))
	for i, w := range enc {
		out[i] = w ^ s.Next()
	}
	return out
}

// unpackVMP312 statically unpacks a VMP 3.12+ (or EP-emulated) PE image using x86.WinEnv.
// It runs the EP loader statically until execution transfers out of VMP sections into
// original executable code (OEP), copies decompressed section contents back into a
// cloned *pe.Image, updates section VirtualSize/Characteristics and EntryPoint, and
// retains Result.WinEnv so downstream iat.Fix can reuse all populated IAT/VMP slots
// with zero redundant EP emulation.
func unpackVMP312(img *pe.Image, vmpInfo pe.VMPSectionInfo, det DetectResult, opts Options) (*Result, error) {
	maxSteps := opts.MaxEPSteps
	if maxSteps == 0 {
		maxSteps = DefaultMaxEPSteps
	}

	out := img.Clone()

	// Snapshot original section metadata before EP emulation so we know which sections
	// started virtual-only (packed) vs already raw-backed.
	origPacked := make(map[int]bool)
	for _, idx := range packedSectionIndices(out) {
		origPacked[idx] = true
	}

	env := x86.NewWinEnv(out)
	env.OnProgress = opts.OnProgress
	if err := env.RunToOEP(maxSteps); err != nil {
		// Even if RunToOEP stopped right before OEP (e.g. a late anti-tamper ExitProcess(0xDEADC0DE)
		// AFTER all packed sections were decompressed AND VMP populated its IAT slots!), keep the
		// live WinEnv & decompressed memory so we recover 100% of sections + IAT + CRT OEP!
		if !env.ReachedOEP {
			allPackedDone := len(origPacked) > 0
			for idx := range origPacked {
				if !env.UnpackedSecs[idx] {
					allPackedDone = false
					break
				}
			}
			if !(allPackedDone && len(env.WrittenSlots) >= 32) {
				return nil, fmt.Errorf("vmp312 EP emulation failed: %w", err)
			}
		}
	}

	// Copy decompressed/modified image bytes back from WinEnv's CPU memory into out.Mem.
	if env.CPU != nil && len(env.CPU.ImgMem) > 0 {
		if len(out.Mem) != len(env.CPU.ImgMem) {
			out.Mem = make([]byte, len(env.CPU.ImgMem))
		}
		copy(out.Mem, env.CPU.ImgMem)
	}

	// Identify decompressed sections: only sections that started virtual-only (packed,
	// i.e. SizeOfRawData==0 && PointerToRawData==0) and were populated during EP execution.
	// Note: WinEnv.UnpackedSecs tracks *all* sections written during EP (including IAT slot
	// writes into raw-backed .idata/.vmp1 on ImportProtection-only binaries), so filter to
	// originally packed sections to distinguish true decompression from IAT slot writes.
	decompSet := make(map[int]bool)
	for secIdx := range origPacked {
		if secIdx < 0 || secIdx >= len(out.Sections) {
			continue
		}
		if env.UnpackedSecs[secIdx] || sectionHasNonZeroBytes(out.Mem, out.Sections[secIdx]) {
			decompSet[secIdx] = true
		}
	}

	decompSecs := make([]int, 0, len(decompSet))
	for secIdx := range decompSet {
		decompSecs = append(decompSecs, secIdx)
	}
	sort.Ints(decompSecs)

	// Fix VirtualSize and Characteristics on decompressed sections so PE serialization
	// writes out the full unpacked data and does not treat unpacked sections as BSS.
	for _, secIdx := range decompSecs {
		sec := &out.Sections[secIdx]
		effSize := sectionEffectiveVirtualSize(out, secIdx)
		if effSize > sec.VirtualSize {
			sec.VirtualSize = effSize
		}
		if sec.VirtualSize == 0 {
			sec.VirtualSize = effectiveAllocatedSize(out, secIdx)
		}
		if sectionHasNonZeroBytes(out.Mem, *sec) {
			sec.Characteristics &^= pe.SCN_CNT_UNINIT_DATA
			if sec.Characteristics&(pe.SCN_CNT_CODE|pe.SCN_CNT_INIT_DATA) == 0 {
				if sec.Characteristics&pe.SCN_MEM_EXECUTE != 0 {
					sec.Characteristics |= pe.SCN_CNT_CODE
				} else {
					sec.Characteristics |= pe.SCN_CNT_INIT_DATA
				}
			}
		}
	}

	var oep uint32
	if env.ReachedOEP && env.OEP != 0 {
		oep = env.OEP
		out.EntryPoint = oep
	} else if fallbackOEP := findCRTOEPFallback(out, vmpInfo); fallbackOEP != 0 {
		// Recovered exact MSVC x64 CRT startup OEP (`sub rsp, 0x28; call __security_init_cookie;
		// add rsp, 0x28; jmp __scrt_common_main_seh`) when EP loader aborted right after unpacking & IAT!
		oep = fallbackOEP
		out.EntryPoint = oep
		env.OEP = oep
	}

	ver := det.Version
	if ver == "" || versionNeedsLayoutRefine(ver) || ver == "3.10+" {
		ver = "3.12"
	}

	wasPacked := len(origPacked) > 0 || vmpInfo.HasPacker
	method := "v312-ep"
	if !wasPacked && oep == 0 {
		method = "none"
	}

	if opts.Verbose {
		fmt.Printf("[unpack] vmp312-ep complete: OEP=0x%X reached=%v decompSecs=%d\n",
			oep, env.ReachedOEP, len(decompSecs))
	}

	return &Result{
		Image:      out,
		VMPInfo:    vmpInfo,
		Version:    ver,
		WasPacked:  wasPacked,
		Method:     method,
		OEP:        oep,
		WinEnv:     env,
		DecompSecs: decompSecs,
	}, nil
}

// sectionEffectiveVirtualSize scans the section's mapped span in img.Mem to find the
// highest non-zero byte offset + 1, bounded by the next section's VirtualAddress.
func sectionEffectiveVirtualSize(img *pe.Image, secIdx int) uint32 {
	sec := img.Sections[secIdx]
	start := sec.VirtualAddress
	if uint64(start) >= uint64(len(img.Mem)) {
		return sec.VirtualSize
	}
	spanEnd := effectiveSectionEnd(img, secIdx)
	if spanEnd <= start {
		return sec.VirtualSize
	}
	mem := img.Mem[start:spanEnd]
	lastNonZero := -1
	for i := len(mem) - 1; i >= 0; i-- {
		if mem[i] != 0 {
			lastNonZero = i
			break
		}
	}
	if lastNonZero < 0 {
		return sec.VirtualSize
	}
	return uint32(lastNonZero + 1)
}

func effectiveAllocatedSize(img *pe.Image, secIdx int) uint32 {
	sec := img.Sections[secIdx]
	end := effectiveSectionEnd(img, secIdx)
	if end <= sec.VirtualAddress {
		return 0
	}
	return end - sec.VirtualAddress
}

func effectiveSectionEnd(img *pe.Image, secIdx int) uint32 {
	sec := img.Sections[secIdx]
	start := sec.VirtualAddress
	limit := uint32(len(img.Mem))
	if img.SizeOfImage > 0 && img.SizeOfImage < limit {
		limit = img.SizeOfImage
	}

	// Upper bound is the lowest VirtualAddress of any subsequent section (sections
	// in PE are ordered by VirtualAddress, but scan safely in case of odd layouts).
	nextVA := limit
	for i, other := range img.Sections {
		if i == secIdx {
			continue
		}
		if other.VirtualAddress > start && other.VirtualAddress < nextVA {
			nextVA = other.VirtualAddress
		}
	}

	span := maxU32(sec.VirtualSize, sec.SizeOfRawData)
	if span == 0 {
		return nextVA
	}
	aligned := img.AlignUp(start+span, img.SectionAlign)
	if aligned < nextVA && aligned > start {
		return aligned
	}
	return nextVA
}

func sectionHasNonZeroBytes(mem []byte, sec pe.Section) bool {
	start := uint64(sec.VirtualAddress)
	span := uint64(maxU32(sec.VirtualSize, sec.SizeOfRawData))
	if start >= uint64(len(mem)) || span == 0 {
		return false
	}
	end := start + span
	if end > uint64(len(mem)) {
		end = uint64(len(mem))
	}
	for _, b := range mem[start:end] {
		if b != 0 {
			return true
		}
	}
	return false
}

// findCRTOEPFallback locates standard MSVC x64 CRT startup (`WinMainCRTStartup` / `mainCRTStartup`:
// `48 83 EC 28 E8 <rel32> 48 83 C4 28 E9 <rel32>` where the called target checks the default x64 GS
// security cookie `0x00002B992DDFA232`) when VMP's EP loader completed unpacking & IAT resolution
// but terminated on a late anti-tamper check right before jumping to OEP.
func findCRTOEPFallback(img *pe.Image, vmpInfo pe.VMPSectionInfo) uint32 {
	if img == nil || !img.Is64 || len(img.Mem) < 0x1000 {
		return 0
	}
	vmpSet := make(map[int]bool, len(vmpInfo.VMPIndices))
	for _, idx := range vmpInfo.VMPIndices {
		vmpSet[idx] = true
	}
	// Default MSVC x64 __security_cookie constant: 0x00002B992DDFA232 (little-endian 6 bytes: 32 A2 DF 2D 99 2B)
	cookieSig := []byte{0x32, 0xA2, 0xDF, 0x2D, 0x99, 0x2B}
	var mingwFallback uint32
	for i, sec := range img.Sections {
		if vmpSet[i] || sec.Characteristics&pe.SCN_MEM_EXECUTE == 0 {
			continue
		}
		lo := int(sec.VirtualAddress)
		hi := lo + int(sec.VirtualSize)
		if hi > len(img.Mem) {
			hi = len(img.Mem)
		}
		if hi-lo < 18 {
			continue
		}
		code := img.Mem[lo:hi]
		for off := 0; off <= len(code)-18; off++ {
			if code[off] == 0x48 && code[off+1] == 0x83 && code[off+2] == 0xEC && code[off+3] == 0x28 &&
				code[off+4] == 0xE8 &&
				code[off+9] == 0x48 && code[off+10] == 0x83 && code[off+11] == 0xC4 && code[off+12] == 0x28 &&
				code[off+13] == 0xE9 {
				rel := int32(binary.LittleEndian.Uint32(code[off+5 : off+9]))
				tgt := int64(lo+off+9) + int64(rel)
				if tgt >= int64(lo) && tgt+64 <= int64(hi) {
					callee := img.Mem[tgt : tgt+64]
					for k := 0; k <= len(callee)-len(cookieSig); k++ {
						match := true
						for j := range cookieSig {
							if callee[k+j] != cookieSig[j] {
								match = false
								break
							}
						}
						if match {
							return uint32(lo + off)
						}
					}
				}
			}
			// MinGW-w64 / GCC x64 mainCRTStartup pattern:
			//   48 83 EC 28  sub rsp, 0x28
			//   C7 05 ... 00 00 00 00  mov dword ptr [rip+...], 0 (__mingw_app_type = 0/1)
			//   E8 ... call __security_init_cookie ; E9 ... jmp __tmainCRTStartup
			if mingwFallback == 0 && off+24 <= len(code) &&
				code[off] == 0x48 && code[off+1] == 0x83 && code[off+2] == 0xEC && code[off+3] == 0x28 &&
				code[off+4] == 0xC7 && code[off+5] == 0x05 && code[off+10] <= 1 && code[off+11] == 0 &&
				code[off+12] == 0 && code[off+13] == 0 && code[off+14] == 0xE8 {
				mingwFallback = uint32(lo + off)
			}
		}
	}
	return mingwFallback
}
