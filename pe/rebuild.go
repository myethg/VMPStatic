package pe

import (
	"encoding/binary"
	"fmt"
	"sort"
	"strings"
)

type RelocFixup struct {
	RVA  uint32
	Type uint8 // 3 = IMAGE_REL_BASED_HIGHLOW (x86), 10 = IMAGE_REL_BASED_DIR64 (x64)
}

type RebuildOptions struct {
	StripVMPIndices            []int // section indices to drop cleanly
	AddRelocs                  []RelocFixup
	ClearDynamicBaseIfNoReloc  bool // clears 0x0040 if .reloc missing/empty
}

// Serialize emits a clean, runnable PE32 or PE32+ file from img.Mem and img metadata.
// It repacks sections on disk aligned to FileAlign, updates all headers and DataDirectories,
// optionally strips specified VMP sections, merges/rebuilds base relocations, clears CheckSum,
// DirBoundImp, and DirSecurity, and optionally clears DllCharDynamicBase when no valid .reloc remains.
func (img *Image) Serialize(opts RebuildOptions) ([]byte, error) {
	if img == nil || len(img.Mem) == 0 {
		return nil, fmt.Errorf("cannot serialize empty PE image")
	}

	secAlign := img.SectionAlign
	if secAlign == 0 {
		secAlign = 0x1000
	}
	fileAlign := img.FileAlign
	if fileAlign == 0 {
		fileAlign = 0x200
	}

	// Build strip set from opts.StripVMPIndices, guarding against accidentally stripping sections
	// that actively host preserved directories (Import, IAT, Resource, Exception, TLS, LoadConfig)
	// unless the caller has already repointed or cleared those directories, wait:
	// Caller (e.g. iat.Fix) updates DirImport/DirIAT to .vmpiat BEFORE calling Serialize,
	// while DirResource/DirException/DirTLS/DirLoadConfig may still point into a stripped VMP section
	// (e.g. Rust/Go packed binaries where VMP moved .pdata/.tls/.loadconfig into .vmp2/.vmp3,
	// or sample 13/14 where ResourceProtection moved .rsrc into .vmp2).
	// If a directory points inside a stripped section, we MUST clear that directory entry so Windows
	// doesn't fail loading due to an invalid/dangling RVA, whereas if it points inside a KEPT section,
	// it is preserved verbatim!
	stripSet := make(map[int]bool, len(opts.StripVMPIndices))
	for _, idx := range opts.StripVMPIndices {
		if idx >= 0 && idx < len(img.Sections) {
			stripSet[idx] = true
		}
	}

	// Collect kept sections along with their virtual payload snapshots from img.Mem.
	type outSection struct {
		sec      Section
		origIdx  int
		payload  []byte // virtual bytes of length payloadLen (trimmed or padded on disk)
		isReloc  bool
	}

	kept := make([]outSection, 0, len(img.Sections)+1)
	keptOrigIdx := make(map[int]bool, len(img.Sections))

	relocDir := img.DataDirs[DirBaseReloc]
	relocSecOrigIdx := -1
	if relocDir.RVA != 0 && relocDir.Size != 0 {
		relocSecOrigIdx = img.SectionOfRVA(relocDir.RVA)
	}

	// Parse existing relocations BEFORE stripping/rebuilding so we can filter out entries targeting
	// stripped sections and merge opts.AddRelocs cleanly.
	var existingRelocs []RelocFixup
	hasExistingReloc := false
	if relocDir.RVA != 0 && relocDir.Size >= 8 && (relocSecOrigIdx < 0 || !stripSet[relocSecOrigIdx]) {
		existingRelocs = parseRelocs(img, relocDir.RVA, relocDir.Size)
		if len(existingRelocs) > 0 {
			hasExistingReloc = true
		}
	}

	for i := range img.Sections {
		if stripSet[i] {
			continue
		}
		s := img.Sections[i]
		keptOrigIdx[i] = true

		vsize := s.VirtualSize
		if vsize == 0 {
			vsize = s.SizeOfRawData
		}
		// Extract the live virtual content of this section from img.Mem.
		var payload []byte
		if vsize > 0 && uint64(s.VirtualAddress) < uint64(len(img.Mem)) {
			avail := uint64(len(img.Mem)) - uint64(s.VirtualAddress)
			copyLen := uint64(vsize)
			if copyLen > avail {
				copyLen = avail
			}
			// Check if this is purely uninitialized BSS (all zeroes & SCN_CNT_UNINIT_DATA without INIT/CODE).
			isPureBSS := (s.Characteristics&(SCN_CNT_UNINIT_DATA|SCN_CNT_CODE|SCN_CNT_INIT_DATA)) == SCN_CNT_UNINIT_DATA &&
				s.SizeOfRawData == 0
			if !isPureBSS {
				payload = make([]byte, copyLen)
				copy(payload, img.Mem[s.VirtualAddress:uint64(s.VirtualAddress)+copyLen])
			} else {
				// Even for .bss, if unpacking wrote non-zero bytes into it, preserve them on disk!
				rawSlice := img.Mem[s.VirtualAddress : uint64(s.VirtualAddress)+copyLen]
				if hasNonZero(rawSlice) {
					payload = make([]byte, copyLen)
					copy(payload, rawSlice)
				}
			}
		}

		isRel := (i == relocSecOrigIdx) || (strings.EqualFold(s.Name, ".reloc") && relocSecOrigIdx == -1)
		kept = append(kept, outSection{
			sec:     s,
			origIdx: i,
			payload: payload,
			isReloc: isRel,
		})
	}

	// Helper checking whether an RVA resides inside any kept section.
	inKeptSection := func(rva uint32) bool {
		for i := range kept {
			s := &kept[i].sec
			span := s.VirtualSize
			if uint32(len(kept[i].payload)) > span {
				span = uint32(len(kept[i].payload))
			}
			if span == 0 {
				continue
			}
			aligned := AlignUp(span, secAlign)
			if rva >= s.VirtualAddress && uint64(rva) < uint64(s.VirtualAddress)+uint64(aligned) {
				return true
			}
		}
		return false
	}

	// Determine final DataDirs (preserving valid dirs in kept sections, clearing BoundImp/Security and
	// any directory pointing into a stripped section).
	outDirs := img.DataDirs
	outDirs[DirBoundImp] = DataDir{}
	outDirs[DirSecurity] = DataDir{}
	for d := 0; d < 16; d++ {
		if d == DirBoundImp || d == DirSecurity || d == DirBaseReloc {
			continue
		}
		if outDirs[d].RVA != 0 && !inKeptSection(outDirs[d].RVA) {
			outDirs[d] = DataDir{}
		}
	}

	// Handle base relocations:
	// - Filter existing relocations to drop entries whose target RVA was in a stripped section.
	// - IMPORTANT: If we have NO valid kept existing relocations (either because .reloc was absent/stripped
	//   or because every existing reloc targeted stripped VMP sections, as in VMP-packed x86/x64 binaries where
	//   VMP stripped the original .reloc!), emitting a partial .reloc table containing ONLY opts.AddRelocs while
	//   leaving DllCharDynamicBase set would crash under ASLR (the rest of .text/.data wouldn't be relocated!).
	//   Therefore, when opts.ClearDynamicBaseIfNoReloc is true and zero kept existing relocations remain,
	//   leave DirBaseReloc empty so DllCharDynamicBase is cleanly cleared below!
	var keptExistingRelocs []RelocFixup
	if hasExistingReloc {
		for _, r := range existingRelocs {
			if len(stripSet) == 0 || inKeptSection(r.RVA) {
				keptExistingRelocs = append(keptExistingRelocs, r)
			}
		}
	}
	hasValidKeptExisting := len(keptExistingRelocs) > 0

	needRebuildReloc := len(opts.AddRelocs) > 0 || (hasExistingReloc && len(stripSet) > 0)
	if needRebuildReloc {
		var merged []RelocFixup
		if !hasValidKeptExisting && opts.ClearDynamicBaseIfNoReloc {
			// Do not fabricate an incomplete .reloc table when no base relocations survive for the original image.
			merged = nil
		} else {
			merged = append(merged, keptExistingRelocs...)
			for _, r := range opts.AddRelocs {
				if r.Type == 0 {
					continue
				}
				merged = append(merged, r)
			}
		}

		if len(merged) == 0 {
			outDirs[DirBaseReloc] = DataDir{}
		} else {
			relocBytes := buildRelocTable(merged)
			placed := false
			// Try writing in-place into an existing kept .reloc section if it has enough virtual room
			// without colliding with the next section's VirtualAddress.
			for i := range kept {
				if !kept[i].isReloc {
					continue
				}
				// Check available VA gap until next section (if any).
				canFitInPlace := true
				if i+1 < len(kept) {
					neededEnd := AlignUp(kept[i].sec.VirtualAddress+uint32(len(relocBytes)), secAlign)
					if neededEnd > kept[i+1].sec.VirtualAddress {
						canFitInPlace = false
					}
				}
				if canFitInPlace {
					kept[i].payload = relocBytes
					kept[i].sec.VirtualSize = uint32(len(relocBytes))
					kept[i].sec.Characteristics = SCN_CNT_INIT_DATA | SCN_MEM_READ | 0x02000000 // IMAGE_SCN_MEM_DISCARDABLE
					outDirs[DirBaseReloc] = DataDir{
						RVA:  kept[i].sec.VirtualAddress,
						Size: uint32(len(relocBytes)),
					}
					placed = true
					break
				}
			}
			if !placed {
				// Append a fresh .reloc section after all kept sections.
				nextVA := computeNextSectionVA(kept, secAlign)
				kept = append(kept, outSection{
					sec: Section{
						Name:            ".reloc",
						VirtualSize:     uint32(len(relocBytes)),
						VirtualAddress:  nextVA,
						Characteristics: SCN_CNT_INIT_DATA | SCN_MEM_READ | 0x02000000,
					},
					origIdx: -1,
					payload: relocBytes,
					isReloc: true,
				})
				outDirs[DirBaseReloc] = DataDir{
					RVA:  nextVA,
					Size: uint32(len(relocBytes)),
				}
			}
		}
	} else {
		// No reloc rebuild requested; verify existing DirBaseReloc still points into a kept section.
		if outDirs[DirBaseReloc].RVA != 0 && !inKeptSection(outDirs[DirBaseReloc].RVA) {
			outDirs[DirBaseReloc] = DataDir{}
		}
	}

	// Update DllCharacteristics if requested and no valid .reloc remains.
	dllChars := img.DllChars
	if opts.ClearDynamicBaseIfNoReloc && (outDirs[DirBaseReloc].RVA == 0 || outDirs[DirBaseReloc].Size == 0) {
		dllChars &^= DllCharDynamicBase
	}

	// Compute header size: must fit DOS + PE + Optional + all kept section headers, aligned to FileAlign.
	minHdrEnd := img.SecTableOff + uint32(len(kept))*40
	outSizeOfHeaders := AlignUp(minHdrEnd, fileAlign)
	if img.SizeOfHeaders > outSizeOfHeaders {
		// Keep original SizeOfHeaders if it's already aligned and doesn't exceed first section VA.
		if len(kept) == 0 || img.SizeOfHeaders <= kept[0].sec.VirtualAddress {
			outSizeOfHeaders = AlignUp(img.SizeOfHeaders, fileAlign)
		}
	}
	if len(kept) > 0 && outSizeOfHeaders > kept[0].sec.VirtualAddress {
		return nil, fmt.Errorf("headers size 0x%X exceeds first section VA 0x%X", outSizeOfHeaders, kept[0].sec.VirtualAddress)
	}

	// Compute disk layout for all kept sections (repacked tightly aligned to FileAlign).
	curRawOff := outSizeOfHeaders
	maxImageEnd := AlignUp(outSizeOfHeaders, secAlign)
	for i := range kept {
		k := &kept[i]
		if len(k.payload) == 0 {
			k.sec.PointerToRawData = 0
			k.sec.SizeOfRawData = 0
		} else {
			rawSz := AlignUp(uint32(len(k.payload)), fileAlign)
			k.sec.PointerToRawData = curRawOff
			k.sec.SizeOfRawData = rawSz
			curRawOff += rawSz
		}
		if k.sec.VirtualSize == 0 && k.sec.SizeOfRawData > 0 {
			k.sec.VirtualSize = k.sec.SizeOfRawData
		}
		span := k.sec.VirtualSize
		if k.sec.SizeOfRawData > span {
			span = k.sec.SizeOfRawData
		}
		if span == 0 {
			span = secAlign
		}
		if end := AlignUp(k.sec.VirtualAddress+span, secAlign); end > maxImageEnd {
			maxImageEnd = end
		}
	}

	out := make([]byte, curRawOff)

	// Copy original DOS + PE + Optional headers up to SecTableOff from img.Mem (or img.Raw).
	copyHdrLen := img.SecTableOff
	if int(copyHdrLen) > len(img.Mem) {
		copyHdrLen = uint32(len(img.Mem))
	}
	copy(out[:copyHdrLen], img.Mem[:copyHdrLen])

	// Patch COFF FileHeader.NumberOfSections.
	coffOff := img.PEOffset + 4
	binary.LittleEndian.PutUint16(out[coffOff+2:coffOff+4], uint16(len(kept)))
	// Clear stale COFF symbol table pointers that would reference invalid file offsets after repacking.
	symPtr := binary.LittleEndian.Uint32(out[coffOff+8 : coffOff+12])
	if symPtr != 0 {
		binary.LittleEndian.PutUint32(out[coffOff+8:coffOff+12], 0)
		binary.LittleEndian.PutUint32(out[coffOff+12:coffOff+16], 0)
	}

	// Patch OptionalHeader fields.
	optOff := img.OptHeaderOff
	binary.LittleEndian.PutUint32(out[optOff+16:optOff+20], img.EntryPoint)
	if img.Is64 {
		binary.LittleEndian.PutUint64(out[optOff+24:optOff+32], img.ImageBase)
	} else {
		binary.LittleEndian.PutUint32(out[optOff+28:optOff+32], uint32(img.ImageBase))
	}
	binary.LittleEndian.PutUint32(out[optOff+32:optOff+36], secAlign)
	binary.LittleEndian.PutUint32(out[optOff+36:optOff+40], fileAlign)
	binary.LittleEndian.PutUint32(out[optOff+56:optOff+60], maxImageEnd)
	binary.LittleEndian.PutUint32(out[optOff+60:optOff+64], outSizeOfHeaders)
	binary.LittleEndian.PutUint32(out[optOff+64:optOff+68], 0) // Zero CheckSum
	binary.LittleEndian.PutUint16(out[optOff+68:optOff+70], img.Subsystem)
	binary.LittleEndian.PutUint16(out[optOff+70:optOff+72], dllChars)

	// Patch all 16 DataDirectories (up to what fits in OptHdrSize).
	optHdrSize := img.optHdrSize
	if optHdrSize == 0 && img.SecTableOff > img.OptHeaderOff {
		optHdrSize = uint16(img.SecTableOff - img.OptHeaderOff)
	}
	var ddOff uint32
	if img.Is64 {
		ddOff = optOff + 112
	} else {
		ddOff = optOff + 96
	}
	numDD := binary.LittleEndian.Uint32(out[ddOff-4 : ddOff])
	if numDD > 16 {
		numDD = 16
	}
	for i := uint32(0); i < numDD; i++ {
		off := ddOff + i*8
		if off+8 > optOff+uint32(optHdrSize) {
			break
		}
		binary.LittleEndian.PutUint32(out[off:off+4], outDirs[i].RVA)
		binary.LittleEndian.PutUint32(out[off+4:off+8], outDirs[i].Size)
	}

	// Write section headers and section data.
	for i := range kept {
		k := &kept[i]
		shOff := img.SecTableOff + uint32(i)*40
		// Clear 40-byte slot first.
		for b := uint32(0); b < 40; b++ {
			out[shOff+b] = 0
		}
		name := k.sec.Name
		if len(name) > 8 {
			name = name[:8]
		}
		copy(out[shOff:shOff+8], name)
		binary.LittleEndian.PutUint32(out[shOff+8:shOff+12], k.sec.VirtualSize)
		binary.LittleEndian.PutUint32(out[shOff+12:shOff+16], k.sec.VirtualAddress)
		binary.LittleEndian.PutUint32(out[shOff+16:shOff+20], k.sec.SizeOfRawData)
		binary.LittleEndian.PutUint32(out[shOff+20:shOff+24], k.sec.PointerToRawData)
		binary.LittleEndian.PutUint32(out[shOff+36:shOff+40], k.sec.Characteristics)

		if len(k.payload) > 0 && k.sec.PointerToRawData > 0 {
			copy(out[k.sec.PointerToRawData:k.sec.PointerToRawData+uint32(len(k.payload))], k.payload)
		}
	}

	return out, nil
}

func computeNextSectionVA[T interface{ ~struct {
	sec     Section
	origIdx int
	payload []byte
	isReloc bool
} }](kept []T, secAlign uint32) uint32 {
	var nextVA uint32 = secAlign
	for i := range kept {
		s := struct {
			sec     Section
			origIdx int
			payload []byte
			isReloc bool
		}(kept[i])
		span := s.sec.VirtualSize
		if uint32(len(s.payload)) > span {
			span = uint32(len(s.payload))
		}
		if span == 0 {
			span = secAlign
		}
		if end := AlignUp(s.sec.VirtualAddress+span, secAlign); end > nextVA {
			nextVA = end
		}
	}
	return nextVA
}

func hasNonZero(b []byte) bool {
	for _, v := range b {
		if v != 0 {
			return true
		}
	}
	return false
}

// parseRelocs extracts all non-padding base relocation entries from the PE base relocation table in img.Mem.
func parseRelocs(img *Image, dirRVA, dirSize uint32) []RelocFixup {
	if dirRVA == 0 || dirSize < 8 {
		return nil
	}
	if uint64(dirRVA)+uint64(dirSize) > uint64(len(img.Mem)) {
		if uint64(dirRVA) >= uint64(len(img.Mem)) {
			return nil
		}
		dirSize = uint32(uint64(len(img.Mem)) - uint64(dirRVA))
	}

	var out []RelocFixup
	var pos uint32
	for pos+8 <= dirSize {
		pageRVA, ok1 := img.readU32RVA(dirRVA + pos)
		blockSz, ok2 := img.readU32RVA(dirRVA + pos + 4)
		if !ok1 || !ok2 || blockSz < 8 || pos+blockSz > dirSize {
			break
		}
		numEntries := (blockSz - 8) / 2
		for i := uint32(0); i < numEntries; i++ {
			word, ok := img.readU16RVA(dirRVA + pos + 8 + i*2)
			if !ok {
				break
			}
			typ := uint8(word >> 12)
			off := uint32(word & 0x0FFF)
			if typ == 0 { // IMAGE_REL_BASED_ABSOLUTE (padding)
				continue
			}
			out = append(out, RelocFixup{
				RVA:  pageRVA + off,
				Type: typ,
			})
		}
		pos += blockSz
	}
	return out
}

// buildRelocTable deduplicates, sorts by 4KB page RVA and offset, and encodes standard
// PE IMAGE_BASE_RELOCATION blocks (each 4-byte aligned with IMAGE_REL_BASED_ABSOLUTE padding if odd).
func buildRelocTable(fixups []RelocFixup) []byte {
	if len(fixups) == 0 {
		return nil
	}

	// Deduplicate by (RVA, Type).
	type key struct {
		rva uint32
		typ uint8
	}
	seen := make(map[key]struct{}, len(fixups))
	unique := make([]RelocFixup, 0, len(fixups))
	for _, f := range fixups {
		if f.Type == 0 {
			continue
		}
		k := key{rva: f.RVA, typ: f.Type}
		if _, exists := seen[k]; exists {
			continue
		}
		seen[k] = struct{}{}
		unique = append(unique, f)
	}
	if len(unique) == 0 {
		return nil
	}

	sort.Slice(unique, func(i, j int) bool {
		if unique[i].RVA != unique[j].RVA {
			return unique[i].RVA < unique[j].RVA
		}
		return unique[i].Type < unique[j].Type
	})

	// Group into 4KB pages (VirtualAddress = RVA &^ 0xFFF).
	var buf []byte
	for i := 0; i < len(unique); {
		pageRVA := unique[i].RVA &^ 0xFFF
		j := i + 1
		for j < len(unique) && (unique[j].RVA&^0xFFF) == pageRVA {
			j++
		}
		count := j - i
		paddedCount := count
		if (paddedCount & 1) != 0 {
			paddedCount++ // 4-byte align SizeOfBlock
		}
		blockSz := uint32(8 + paddedCount*2)
		start := len(buf)
		buf = append(buf, make([]byte, blockSz)...)
		binary.LittleEndian.PutUint32(buf[start:start+4], pageRVA)
		binary.LittleEndian.PutUint32(buf[start+4:start+8], blockSz)
		for k := 0; k < count; k++ {
			f := unique[i+k]
			word := (uint16(f.Type) << 12) | uint16(f.RVA&0xFFF)
			binary.LittleEndian.PutUint16(buf[start+8+k*2:start+10+k*2], word)
		}
		// Any trailing padding entry is already 0 (IMAGE_REL_BASED_ABSOLUTE).
		i = j
	}
	return buf
}
