package pe

import (
	"encoding/binary"
	"fmt"
	"strings"
)

const (
	DOSSignature  = 0x5A4D
	NTSignature   = 0x00004550
	PE32Magic     = 0x010B
	PE32PlusMagic = 0x020B

	DirExport     = 0
	DirImport     = 1
	DirResource   = 2
	DirException  = 3
	DirSecurity   = 4
	DirBaseReloc  = 5
	DirDebug      = 6
	DirTLS        = 9
	DirLoadConfig = 10
	DirBoundImp   = 11
	DirIAT        = 12
	DirDelayImp   = 13
	DirCLR        = 14

	SCN_CNT_CODE        = 0x00000020
	SCN_CNT_INIT_DATA   = 0x00000040
	SCN_CNT_UNINIT_DATA = 0x00000080
	SCN_MEM_EXECUTE     = 0x20000000
	SCN_MEM_READ        = 0x40000000
	SCN_MEM_WRITE       = 0x80000000

	DllCharDynamicBase = 0x0040
)

type DataDir struct {
	RVA  uint32
	Size uint32
}

type Section struct {
	Name             string
	VirtualSize      uint32
	VirtualAddress   uint32
	SizeOfRawData    uint32
	PointerToRawData uint32
	Characteristics  uint32
}

type ImportEntry struct {
	DLL       string
	Name      string // empty if ByOrdinal
	Ordinal   uint16
	ByOrdinal bool
	Hint      uint16
	IATRVA    uint32 // FirstThunk RVA of this entry
	INTRVA    uint32 // OriginalFirstThunk RVA (0 if none)
}

type VMPSectionInfo struct {
	VMPIndices    []int  // indices in Image.Sections belonging to VMP (section-name-agnostic!)
	OrigIndices   []int  // non-VMP original sections
	HasPacker     bool   // true if original sections have SizeOfRawData==0 or EP is in last VMP section with empty raw sections
	HasImportProt bool   // true if outer PE Import Directory has <=2 imports per DLL and EP is in VMP section
	VMPCodeIdx    int    // index of first VMP code/thunk section (e.g. .vmp0 / .sec0), -1 if none
	VMPLoaderIdx  int    // index of last VMP section holding EP/packer, -1 if none
	VersionHint   string // e.g. "3.12+", "3.9-3.10", "3.x", "2.x"
}

type Image struct {
	Raw           []byte // original raw input file bytes (preserved untouched for MemoryProtection!)
	Mem           []byte // flat virtual-memory image of length SizeOfImage (index = RVA)
	Is64          bool
	IsDLL         bool   // true if COFF FileHeader.Characteristics has IMAGE_FILE_DLL (0x2000)
	Characteristics uint16
	Machine       uint16
	ImageBase     uint64
	EntryPoint    uint32 // AddressOfEntryPoint RVA
	SectionAlign  uint32
	FileAlign     uint32
	SizeOfImage   uint32
	SizeOfHeaders uint32
	Subsystem     uint16
	DllChars      uint16
	PEOffset      uint32
	OptHeaderOff  uint32
	SecTableOff   uint32
	DataDirs      [16]DataDir
	Sections      []Section
	Imports       []ImportEntry // parsed from outer PE Import Directory

	optHdrSize uint16
}

// AlignUp rounds v up to the next multiple of align.
func AlignUp(v, align uint32) uint32 {
	if align == 0 {
		return v
	}
	rem := v % align
	if rem == 0 {
		return v
	}
	return v + (align - rem)
}

// AlignUp rounds v up to the next multiple of align.
func (img *Image) AlignUp(v, align uint32) uint32 {
	return AlignUp(v, align)
}

// Parse parses a PE32 or PE32+ image from raw file bytes and maps it into a flat virtual image.
func Parse(raw []byte) (*Image, error) {
	if len(raw) < 0x40 {
		return nil, fmt.Errorf("file too small for DOS header (%d bytes)", len(raw))
	}
	if binary.LittleEndian.Uint16(raw[0:2]) != DOSSignature {
		return nil, fmt.Errorf("invalid DOS signature: 0x%04X", binary.LittleEndian.Uint16(raw[0:2]))
	}
	peOff := binary.LittleEndian.Uint32(raw[0x3C:0x40])
	if uint64(peOff)+24 > uint64(len(raw)) {
		return nil, fmt.Errorf("PE header offset 0x%X out of bounds (file size %d)", peOff, len(raw))
	}
	if binary.LittleEndian.Uint32(raw[peOff:peOff+4]) != NTSignature {
		return nil, fmt.Errorf("invalid NT signature at 0x%X", peOff)
	}

	coffOff := peOff + 4
	machine := binary.LittleEndian.Uint16(raw[coffOff : coffOff+2])
	numSections := binary.LittleEndian.Uint16(raw[coffOff+2 : coffOff+4])
	optHdrSize := binary.LittleEndian.Uint16(raw[coffOff+16 : coffOff+18])
	fileChars := binary.LittleEndian.Uint16(raw[coffOff+18 : coffOff+20])

	optOff := peOff + 24
	if uint64(optOff)+2 > uint64(len(raw)) {
		return nil, fmt.Errorf("optional header out of bounds")
	}
	magic := binary.LittleEndian.Uint16(raw[optOff : optOff+2])
	var is64 bool
	var minOptSize uint16
	switch magic {
	case PE32Magic:
		is64 = false
		minOptSize = 96
	case PE32PlusMagic:
		is64 = true
		minOptSize = 112
	default:
		return nil, fmt.Errorf("unsupported optional header magic: 0x%04X", magic)
	}
	if optHdrSize < minOptSize || uint64(optOff)+uint64(optHdrSize) > uint64(len(raw)) {
		return nil, fmt.Errorf("optional header size %d invalid or out of bounds", optHdrSize)
	}

	entryPoint := binary.LittleEndian.Uint32(raw[optOff+16 : optOff+20])
	var imageBase uint64
	if is64 {
		imageBase = binary.LittleEndian.Uint64(raw[optOff+24 : optOff+32])
	} else {
		imageBase = uint64(binary.LittleEndian.Uint32(raw[optOff+28 : optOff+32]))
	}

	secAlign := binary.LittleEndian.Uint32(raw[optOff+32 : optOff+36])
	fileAlign := binary.LittleEndian.Uint32(raw[optOff+36 : optOff+40])
	if secAlign == 0 {
		secAlign = 0x1000
	}
	if fileAlign == 0 {
		fileAlign = 0x200
	}
	sizeOfImage := binary.LittleEndian.Uint32(raw[optOff+56 : optOff+60])
	sizeOfHeaders := binary.LittleEndian.Uint32(raw[optOff+60 : optOff+64])
	subsystem := binary.LittleEndian.Uint16(raw[optOff+68 : optOff+70])
	dllChars := binary.LittleEndian.Uint16(raw[optOff+70 : optOff+72])

	var ddOff uint32
	if is64 {
		ddOff = optOff + 112
	} else {
		ddOff = optOff + 96
	}
	numRvaAndSizes := binary.LittleEndian.Uint32(raw[ddOff-4 : ddOff])
	if numRvaAndSizes > 16 {
		numRvaAndSizes = 16
	}

	var dataDirs [16]DataDir
	for i := uint32(0); i < numRvaAndSizes; i++ {
		off := ddOff + i*8
		if uint64(off)+8 > uint64(optOff)+uint64(optHdrSize) {
			break
		}
		dataDirs[i] = DataDir{
			RVA:  binary.LittleEndian.Uint32(raw[off : off+4]),
			Size: binary.LittleEndian.Uint32(raw[off+4 : off+8]),
		}
	}

	secTableOff := optOff + uint32(optHdrSize)
	if uint64(secTableOff)+uint64(numSections)*40 > uint64(len(raw)) {
		return nil, fmt.Errorf("section table out of bounds (%d sections at 0x%X)", numSections, secTableOff)
	}

	sections := make([]Section, numSections)
	maxEnd := sizeOfImage
	for i := uint16(0); i < numSections; i++ {
		off := secTableOff + uint32(i)*40
		name := strings.TrimRight(string(raw[off:off+8]), "\x00")
		vs := binary.LittleEndian.Uint32(raw[off+8 : off+12])
		va := binary.LittleEndian.Uint32(raw[off+12 : off+16])
		rs := binary.LittleEndian.Uint32(raw[off+16 : off+20])
		rp := binary.LittleEndian.Uint32(raw[off+20 : off+24])
		ch := binary.LittleEndian.Uint32(raw[off+36 : off+40])
		sections[i] = Section{
			Name:             name,
			VirtualSize:      vs,
			VirtualAddress:   va,
			SizeOfRawData:    rs,
			PointerToRawData: rp,
			Characteristics:  ch,
		}
		span := vs
		if rs > span {
			span = rs
		}
		if end := AlignUp(va+span, secAlign); end > maxEnd {
			maxEnd = end
		}
	}
	if maxEnd == 0 {
		maxEnd = AlignUp(sizeOfHeaders, secAlign)
		if maxEnd == 0 {
			maxEnd = secAlign
		}
	}

	rawCopy := make([]byte, len(raw))
	copy(rawCopy, raw)

	mem := make([]byte, maxEnd)
	hdrCopy := sizeOfHeaders
	if hdrCopy == 0 {
		hdrCopy = secTableOff + uint32(numSections)*40
	}
	if int(hdrCopy) > len(rawCopy) {
		hdrCopy = uint32(len(rawCopy))
	}
	if int(hdrCopy) > len(mem) {
		hdrCopy = uint32(len(mem))
	}
	copy(mem[:hdrCopy], rawCopy[:hdrCopy])

	for i := range sections {
		s := &sections[i]
		if s.SizeOfRawData == 0 || s.PointerToRawData == 0 {
			continue
		}
		if uint64(s.PointerToRawData) >= uint64(len(rawCopy)) {
			continue
		}
		avail := uint64(len(rawCopy)) - uint64(s.PointerToRawData)
		copyLen := uint64(s.SizeOfRawData)
		if copyLen > avail {
			copyLen = avail
		}
		if uint64(s.VirtualAddress) >= uint64(len(mem)) {
			continue
		}
		if uint64(s.VirtualAddress)+copyLen > uint64(len(mem)) {
			copyLen = uint64(len(mem)) - uint64(s.VirtualAddress)
		}
		copy(mem[s.VirtualAddress:uint64(s.VirtualAddress)+copyLen],
			rawCopy[s.PointerToRawData:uint64(s.PointerToRawData)+copyLen])
	}

	img := &Image{
		Raw:             rawCopy,
		Mem:             mem,
		Is64:            is64,
		IsDLL:           (fileChars & 0x2000) != 0,
		Characteristics: fileChars,
		Machine:         machine,
		ImageBase:     imageBase,
		EntryPoint:    entryPoint,
		SectionAlign:  secAlign,
		FileAlign:     fileAlign,
		SizeOfImage:   maxEnd,
		SizeOfHeaders: sizeOfHeaders,
		Subsystem:     subsystem,
		DllChars:      dllChars,
		PEOffset:      peOff,
		OptHeaderOff:  optOff,
		SecTableOff:   secTableOff,
		DataDirs:      dataDirs,
		Sections:      sections,
		optHdrSize:    optHdrSize,
	}
	img.Imports = img.ParseImports()
	return img, nil
}

// Clone returns a deep copy of the Image.
func (img *Image) Clone() *Image {
	if img == nil {
		return nil
	}
	cp := *img
	if img.Raw != nil {
		cp.Raw = make([]byte, len(img.Raw))
		copy(cp.Raw, img.Raw)
	}
	if img.Mem != nil {
		cp.Mem = make([]byte, len(img.Mem))
		copy(cp.Mem, img.Mem)
	}
	if img.Sections != nil {
		cp.Sections = make([]Section, len(img.Sections))
		copy(cp.Sections, img.Sections)
	}
	if img.Imports != nil {
		cp.Imports = make([]ImportEntry, len(img.Imports))
		copy(cp.Imports, img.Imports)
	}
	return &cp
}

// PtrSize returns 8 for PE32+ (x64) and 4 for PE32 (x86).
func (img *Image) PtrSize() int {
	if img.Is64 {
		return 8
	}
	return 4
}

// InImage reports whether va lies within [ImageBase, ImageBase + SizeOfImage).
func (img *Image) InImage(va uint64) bool {
	if va < img.ImageBase {
		return false
	}
	off := va - img.ImageBase
	return off < uint64(len(img.Mem))
}

func (img *Image) sectionMappedSize(s *Section) uint32 {
	sz := s.VirtualSize
	if sz == 0 {
		sz = s.SizeOfRawData
	}
	if s.SizeOfRawData > sz {
		sz = s.SizeOfRawData
	}
	return AlignUp(sz, img.SectionAlign)
}

// SectionOfRVA returns the index of the section containing rva, or -1 if none.
func (img *Image) SectionOfRVA(rva uint32) int {
	for i := range img.Sections {
		s := &img.Sections[i]
		sz := s.VirtualSize
		if s.SizeOfRawData > sz {
			sz = s.SizeOfRawData
		}
		if sz == 0 {
			continue
		}
		if rva >= s.VirtualAddress && uint64(rva) < uint64(s.VirtualAddress)+uint64(sz) {
			return i
		}
	}
	// Fallback to page-aligned virtual span if RVA lands in section padding.
	for i := range img.Sections {
		s := &img.Sections[i]
		span := img.sectionMappedSize(s)
		if span == 0 {
			continue
		}
		if rva >= s.VirtualAddress && uint64(rva) < uint64(s.VirtualAddress)+uint64(span) {
			return i
		}
	}
	return -1
}

// SectionOfVA returns the index of the section containing va, or -1 if none.
func (img *Image) SectionOfVA(va uint64) int {
	if va < img.ImageBase {
		return -1
	}
	off := va - img.ImageBase
	if off > 0xFFFFFFFF {
		return -1
	}
	return img.SectionOfRVA(uint32(off))
}

// RVAToOffset maps an RVA to a raw file offset in Raw, or returns false if unbacked.
func (img *Image) RVAToOffset(rva uint32) (uint32, bool) {
	if rva < img.SizeOfHeaders && int(rva) < len(img.Raw) {
		return rva, true
	}
	for i := range img.Sections {
		s := &img.Sections[i]
		if s.SizeOfRawData == 0 {
			continue
		}
		if rva >= s.VirtualAddress && uint64(rva) < uint64(s.VirtualAddress)+uint64(s.SizeOfRawData) {
			off := uint64(s.PointerToRawData) + uint64(rva-s.VirtualAddress)
			if off < uint64(len(img.Raw)) {
				return uint32(off), true
			}
		}
	}
	return 0, false
}

// ReadBytesRVA returns a slice view into Mem at [rva, rva+n) and true, or (nil, false) if out of bounds.
func (img *Image) ReadBytesRVA(rva, n uint32) ([]byte, bool) {
	start := uint64(rva)
	end := start + uint64(n)
	if end > uint64(len(img.Mem)) {
		return nil, false
	}
	return img.Mem[start:end], true
}

// WriteBytesRVA writes b into Mem starting at rva, returning false if out of bounds.
func (img *Image) WriteBytesRVA(rva uint32, b []byte) bool {
	start := uint64(rva)
	end := start + uint64(len(b))
	if end > uint64(len(img.Mem)) {
		return false
	}
	copy(img.Mem[start:end], b)
	return true
}

func (img *Image) vaToRVA(va uint64, size uint64) (uint64, bool) {
	if va < img.ImageBase {
		return 0, false
	}
	rva := va - img.ImageBase
	if rva+size > uint64(len(img.Mem)) || rva+size < rva {
		return 0, false
	}
	return rva, true
}

func (img *Image) ReadU8(va uint64) (uint8, bool) {
	rva, ok := img.vaToRVA(va, 1)
	if !ok {
		return 0, false
	}
	return img.Mem[rva], true
}

func (img *Image) ReadU16(va uint64) (uint16, bool) {
	rva, ok := img.vaToRVA(va, 2)
	if !ok {
		return 0, false
	}
	return binary.LittleEndian.Uint16(img.Mem[rva : rva+2]), true
}

func (img *Image) ReadU32(va uint64) (uint32, bool) {
	rva, ok := img.vaToRVA(va, 4)
	if !ok {
		return 0, false
	}
	return binary.LittleEndian.Uint32(img.Mem[rva : rva+4]), true
}

func (img *Image) ReadU64(va uint64) (uint64, bool) {
	rva, ok := img.vaToRVA(va, 8)
	if !ok {
		return 0, false
	}
	return binary.LittleEndian.Uint64(img.Mem[rva : rva+8]), true
}

func (img *Image) WriteU8(va uint64, v uint8) bool {
	rva, ok := img.vaToRVA(va, 1)
	if !ok {
		return false
	}
	img.Mem[rva] = v
	return true
}

func (img *Image) WriteU16(va uint64, v uint16) bool {
	rva, ok := img.vaToRVA(va, 2)
	if !ok {
		return false
	}
	binary.LittleEndian.PutUint16(img.Mem[rva:rva+2], v)
	return true
}

func (img *Image) WriteU32(va uint64, v uint32) bool {
	rva, ok := img.vaToRVA(va, 4)
	if !ok {
		return false
	}
	binary.LittleEndian.PutUint32(img.Mem[rva:rva+4], v)
	return true
}

func (img *Image) WriteU64(va uint64, v uint64) bool {
	rva, ok := img.vaToRVA(va, 8)
	if !ok {
		return false
	}
	binary.LittleEndian.PutUint64(img.Mem[rva:rva+8], v)
	return true
}

// Internal RVA integer helpers used by PE parser/rebuilder.
func (img *Image) readU16RVA(rva uint32) (uint16, bool) {
	if uint64(rva)+2 > uint64(len(img.Mem)) {
		return 0, false
	}
	return binary.LittleEndian.Uint16(img.Mem[rva : rva+2]), true
}

func (img *Image) readU32RVA(rva uint32) (uint32, bool) {
	if uint64(rva)+4 > uint64(len(img.Mem)) {
		return 0, false
	}
	return binary.LittleEndian.Uint32(img.Mem[rva : rva+4]), true
}

func (img *Image) readU64RVA(rva uint32) (uint64, bool) {
	if uint64(rva)+8 > uint64(len(img.Mem)) {
		return 0, false
	}
	return binary.LittleEndian.Uint64(img.Mem[rva : rva+8]), true
}

// ReadCStringRVA reads a null-terminated ASCII string from Mem starting at rva (up to maxLen bytes).
func (img *Image) ReadCStringRVA(rva uint32, maxLen int) (string, bool) {
	if maxLen <= 0 || uint64(rva) >= uint64(len(img.Mem)) {
		return "", false
	}
	limit := uint64(rva) + uint64(maxLen)
	if limit > uint64(len(img.Mem)) {
		limit = uint64(len(img.Mem))
	}
	for p := uint64(rva); p < limit; p++ {
		if img.Mem[p] == 0 {
			return string(img.Mem[rva:p]), true
		}
	}
	return string(img.Mem[rva:limit]), false
}

// AppendSection appends a new section after all existing sections, extending Mem and SizeOfImage.
// Returns the section's aligned VirtualAddress and its index in img.Sections.
func (img *Image) AppendSection(name string, data []byte, chars uint32) (rva uint32, secIdx int) {
	secAlign := img.SectionAlign
	if secAlign == 0 {
		secAlign = 0x1000
	}
	fileAlign := img.FileAlign
	if fileAlign == 0 {
		fileAlign = 0x200
	}

	nextVA := AlignUp(uint32(len(img.Mem)), secAlign)
	for i := range img.Sections {
		s := &img.Sections[i]
		span := s.VirtualSize
		if s.SizeOfRawData > span {
			span = s.SizeOfRawData
		}
		if span == 0 {
			span = secAlign
		}
		if end := AlignUp(s.VirtualAddress+span, secAlign); end > nextVA {
			nextVA = end
		}
	}
	if nextVA == 0 {
		nextVA = secAlign
	}

	if len(name) > 8 {
		name = name[:8]
	}
	vsize := uint32(len(data))
	rsize := AlignUp(vsize, fileAlign)
	allocSpan := AlignUp(vsize, secAlign)
	if allocSpan == 0 {
		allocSpan = secAlign
	}
	newSizeOfImage := nextVA + allocSpan

	if uint64(newSizeOfImage) > uint64(len(img.Mem)) {
		grown := make([]byte, newSizeOfImage)
		copy(grown, img.Mem)
		img.Mem = grown
	}
	copy(img.Mem[nextVA:nextVA+vsize], data)

	sec := Section{
		Name:            name,
		VirtualSize:     vsize,
		VirtualAddress:  nextVA,
		SizeOfRawData:   rsize,
		Characteristics: chars,
	}
	img.Sections = append(img.Sections, sec)
	img.SizeOfImage = newSizeOfImage
	return nextVA, len(img.Sections) - 1
}

// ParseImports parses the PE Import Directory from img.Mem, supporting PE32 and PE32+,
// both OriginalFirstThunk (INT) and FirstThunk fallback, and both name and ordinal imports.
func (img *Image) ParseImports() []ImportEntry {
	impDir := img.DataDirs[DirImport]
	if impDir.RVA == 0 || uint64(impDir.RVA)+20 > uint64(len(img.Mem)) {
		return nil
	}

	ptrSz := uint32(img.PtrSize())
	var ordinalMask uint64
	if img.Is64 {
		ordinalMask = 1 << 63
	} else {
		ordinalMask = 1 << 31
	}

	var entries []ImportEntry
	const maxDescriptors = 4096
	const maxThunksPerDLL = 65536

	for d := uint32(0); d < maxDescriptors; d++ {
		descRVA := impDir.RVA + d*20
		if uint64(descRVA)+20 > uint64(len(img.Mem)) {
			break
		}
		oft, _ := img.readU32RVA(descRVA)
		nameRVA, _ := img.readU32RVA(descRVA + 12)
		ft, _ := img.readU32RVA(descRVA + 16)
		if oft == 0 && nameRVA == 0 && ft == 0 {
			break
		}
		if nameRVA == 0 {
			continue
		}
		dllName, ok := img.ReadCStringRVA(nameRVA, 260)
		if !ok || dllName == "" {
			continue
		}

		thunkRVA := oft
		if thunkRVA == 0 {
			thunkRVA = ft
		}
		if thunkRVA == 0 {
			continue
		}

		iatBase := ft
		if iatBase == 0 {
			iatBase = oft
		}

		for idx := uint32(0); idx < maxThunksPerDLL; idx++ {
			curRVA := thunkRVA + idx*ptrSz
			var val uint64
			if img.Is64 {
				val, ok = img.readU64RVA(curRVA)
			} else {
				var v32 uint32
				v32, ok = img.readU32RVA(curRVA)
				val = uint64(v32)
			}
			if !ok || val == 0 {
				break
			}

			var intRVA uint32
			if oft != 0 {
				intRVA = oft + idx*ptrSz
			}
			entry := ImportEntry{
				DLL:    dllName,
				IATRVA: iatBase + idx*ptrSz,
				INTRVA: intRVA,
			}
			if (val & ordinalMask) != 0 {
				entry.ByOrdinal = true
				entry.Ordinal = uint16(val & 0xFFFF)
			} else {
				hnRVA := uint32(val)
				hint, okH := img.readU16RVA(hnRVA)
				fnName, okN := img.ReadCStringRVA(hnRVA+2, 512)
				if !okH || !okN {
					continue
				}
				entry.Hint = hint
				entry.Name = fnName
			}
			entries = append(entries, entry)
		}
	}

	return entries
}
