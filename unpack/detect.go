package unpack

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"

	"github.com/notsnakesilent/VMPStatic/pe"
)

// DetectResult describes VMProtect detection and version classification for a PE image.
type DetectResult struct {
	Detected bool
	Version  string // e.g. "3.12+", "3.10+", "3.9+", "3.0X", "2.XX-3.XX", "1.X-3.XX", "2.X"
	Options  string // e.g. "Packed", "Min protection", "DS", "ImportProtection"
}

func (r DetectResult) String() string {
	if !r.Detected {
		return ""
	}
	s := "VMProtect"
	if r.Version != "" {
		s += " v" + r.Version
	}
	if r.Options != "" {
		s += " [" + r.Options + "]"
	}
	return s
}

// Detect classifies whether img is protected by VMProtect and estimates its version,
// preserving all legacy VMP 1.x-3.10 heuristics from baseline VMPStatic while adding
// section-name-agnostic VMP 3.12+ detection (including custom/randomized section names
// such as .sec0/.abc0/.qvizg/.pap79/.ompsd).
func Detect(img *pe.Image) DetectResult {
	if img == nil {
		return DetectResult{}
	}
	if isNetAssembly(img) {
		return DetectResult{}
	}

	vmpInfo := img.ClassifyVMP()

	result := detectByVMPSections(img)
	if !result.Detected {
		result = detectByEntryPoint(img)
	}
	if !result.Detected {
		result = detectBySectionCharacteristics(img)
	}
	if !result.Detected && detectVMP2Heuristic(img) {
		result.Detected = true
		result.Version = "2.X"
	}
	if !result.Detected {
		result = detectVMP310(img)
	}
	if !result.Detected {
		result = detectByVMPInfo(img, vmpInfo)
	}
	if !result.Detected {
		result = detectByDeepScan(img)
	}

	result = checkPackedVariant(img, result)

	// Reject minimal non-VMP layouts preserved from baseline detector, unless
	// structural classification clearly identified a VMP packer/loader layout.
	if result.Detected {
		switch {
		case len(img.Sections) < 3:
			result.Detected = false
		case len(img.Sections) == 3 && img.Sections[0].SizeOfRawData == 0 && !vmpInfo.HasPacker:
			result.Detected = false
		}
	}

	// Refine version hint from ClassifyVMP when generic or when 3.12+ structure is confirmed.
	if result.Detected && (versionNeedsLayoutRefine(result.Version) || (result.Version == "3.10+" && vmpInfo.VersionHint == "3.12+")) {
		if vmpInfo.VersionHint != "" {
			result.Version = vmpInfo.VersionHint
		}
	}

	// Annotate detected options cleanly.
	if result.Detected {
		if vmpInfo.HasPacker && !strings.Contains(result.Options, "Packed") {
			appendOption(&result, "Packed")
		}
		if vmpInfo.HasImportProt && !strings.Contains(result.Options, "ImportProtection") {
			appendOption(&result, "ImportProtection")
		}
	}

	return result
}

func appendOption(res *DetectResult, opt string) {
	if opt == "" {
		return
	}
	if res.Options != "" {
		res.Options += ", "
	}
	res.Options += opt
}

func versionNeedsLayoutRefine(v string) bool {
	switch v {
	case "", "2.X", "2.XX-3.XX", "1.X-3.XX", "old", "new":
		return true
	default:
		return false
	}
}

func isNetAssembly(img *pe.Image) bool {
	return img.DataDirs[pe.DirCLR].RVA != 0 && img.DataDirs[pe.DirCLR].Size > 0
}

func getRelocsSection(img *pe.Image) int {
	for i, s := range img.Sections {
		if s.Name == ".reloc" {
			return i
		}
	}
	rva := img.DataDirs[pe.DirBaseReloc].RVA
	if rva == 0 {
		return -1
	}
	return img.SectionOfRVA(rva)
}

func getResourceSection(img *pe.Image) int {
	for i, s := range img.Sections {
		if s.Name == ".rsrc" {
			return i
		}
	}
	rva := img.DataDirs[pe.DirResource].RVA
	if rva == 0 {
		return -1
	}
	return img.SectionOfRVA(rva)
}

func getEntryPointSection(img *pe.Image) int {
	return img.SectionOfRVA(img.EntryPoint)
}

func isSectionNamePresent(img *pe.Image, name string) bool {
	for _, s := range img.Sections {
		if s.Name == name {
			return true
		}
	}
	return false
}

func getSectionNameCollision(img *pe.Image, suffix1, suffix2 string) string {
	var candidates []string
	for _, s := range img.Sections {
		if strings.HasSuffix(s.Name, suffix1) && len(s.Name) > len(suffix1) {
			prefix := strings.TrimSuffix(s.Name, suffix1)
			candidates = append(candidates, prefix)
		}
	}
	for _, prefix := range candidates {
		if isSectionNamePresent(img, prefix+suffix2) {
			return prefix
		}
	}
	return ""
}

func detectByVMPSections(img *pe.Image) DetectResult {
	result := DetectResult{}
	nSections := len(img.Sections)
	relocIdx := getRelocsSection(img)
	resourceIdx := getResourceSection(img)

	var vmpSectionName string

	for i := nSections - 1; i >= 0; i-- {
		if i == relocIdx || i == resourceIdx {
			continue
		}

		name := img.Sections[i].Name
		if name == "" {
			break
		}
		vmpSectionName = name

		switch {
		case i > 0 && name == ".vmp0":
			result.Detected = true

		case i > 1 && strings.HasSuffix(name, "1"):
			collision := getSectionNameCollision(img, "0", "1")
			if collision != "" && isSectionNamePresent(img, collision+"1") {
				result.Detected = true
			}

		case i > 2 && strings.HasSuffix(name, "2"):
			collision := getSectionNameCollision(img, "1", "2")
			if collision != "" &&
				isSectionNamePresent(img, collision+"1") &&
				isSectionNamePresent(img, collision+"0") {
				result.Detected = true
			}

		case i > 3 && strings.HasSuffix(name, "3"):
			collision := getSectionNameCollision(img, "2", "3")
			if collision != "" &&
				isSectionNamePresent(img, collision+"2") &&
				isSectionNamePresent(img, collision+"1") &&
				isSectionNamePresent(img, collision+"0") {
				result.Detected = true
			}
		}

		break
	}

	if result.Detected {
		if img.Is64 {
			result.Version = "2.XX-3.XX"
		} else {
			result.Version = "1.X-3.XX"
		}
		if strings.HasSuffix(vmpSectionName, "0") {
			result.Options = "Min protection"
		}
	}

	return result
}

func detectBySectionCharacteristics(img *pe.Image) DetectResult {
	vmpCharacteristics := []uint32{
		0x60000060,
		0xE0000060,
		0xE0000040,
		0x68000060,
		0xE2000060,
	}

	for _, s := range img.Sections {
		for _, char := range vmpCharacteristics {
			if s.Characteristics == char && strings.HasPrefix(s.Name, ".vmp") {
				return DetectResult{
					Detected: true,
					Version:  "1.X-3.XX",
				}
			}
		}
	}

	collision := getSectionNameCollision(img, "0", "1")
	if collision != "" {
		for i := 0; i <= 2; i++ {
			sectionName := fmt.Sprintf("%s%d", collision, i)
			if !isSectionNamePresent(img, sectionName) {
				continue
			}
			for _, s := range img.Sections {
				if s.Name != sectionName {
					continue
				}
				for _, char := range vmpCharacteristics {
					if s.Characteristics == char {
						return DetectResult{
							Detected: true,
							Version:  "1.X-3.XX",
						}
					}
				}
			}
		}
	}

	return DetectResult{}
}

// detectVMP310 recognizes VMP 3.10+ packed output even when section names are randomized.
func detectVMP310(img *pe.Image) DetectResult {
	epIdx := getEntryPointSection(img)
	if epIdx < 1 || epIdx >= len(img.Sections) {
		return DetectResult{}
	}

	stub := img.Sections[epIdx]
	const execRead = pe.SCN_MEM_EXECUTE | pe.SCN_MEM_READ
	if stub.Characteristics&execRead != execRead || stub.SizeOfRawData == 0 {
		return DetectResult{}
	}

	packed := 0
	for i := 0; i < epIdx; i++ {
		s := img.Sections[i]
		if s.SizeOfRawData == 0 && s.PointerToRawData == 0 &&
			s.Characteristics&pe.SCN_CNT_UNINIT_DATA == 0 {
			packed++
		}
	}
	if packed < 3 {
		return DetectResult{}
	}

	end := uint64(stub.PointerToRawData) + uint64(stub.SizeOfRawData)
	if end > uint64(len(img.Raw)) {
		return DetectResult{}
	}
	if calculateEntropy(img.Raw[stub.PointerToRawData:end]) < 7.0 {
		return DetectResult{}
	}

	return DetectResult{Detected: true, Version: "3.10+"}
}

// detectByVMPInfo catches renamed/randomized VMP 3.12+ section layouts identified
// structurally by pe.Image.ClassifyVMP (including ImportProtection-only or custom-named
// layouts such as .qvizg/.pap79/.ompsd or .sec0/.sec1/.sec2).
func detectByVMPInfo(img *pe.Image, info pe.VMPSectionInfo) DetectResult {
	if len(info.VMPIndices) == 0 {
		return DetectResult{}
	}
	epIdx := getEntryPointSection(img)
	if info.HasPacker || info.HasImportProt || (info.VMPLoaderIdx >= 0 && info.VMPLoaderIdx == epIdx) {
		ver := info.VersionHint
		if ver == "" {
			ver = "3.12+"
		}
		return DetectResult{
			Detected: true,
			Version:  ver,
		}
	}
	// Non-packed virt-only binary with a clearly identified VMP code section.
	if info.VMPCodeIdx >= 0 && info.VMPCodeIdx < len(img.Sections) {
		sec := img.Sections[info.VMPCodeIdx]
		if sec.SizeOfRawData >= 64*1024 && (sec.Characteristics&pe.SCN_MEM_EXECUTE) != 0 {
			ver := info.VersionHint
			if ver == "" {
				ver = "3.x"
			}
			return DetectResult{
				Detected: true,
				Version:  ver,
				Options:  "Min protection",
			}
		}
	}
	return DetectResult{}
}

func detectByEntryPoint(img *pe.Image) DetectResult {
	epPatterns := []struct {
		pattern string
		version string
		options string
	}{
		{"68 ?? ?? ?? ?? E9", "1.60-2.05", ""},
		{"68 ?? ?? ?? ?? E8", "1.60-2.05", ""},
		{"54 C7 04 24 ?? ?? ?? ?? 9C 60 C7 44 24 ?? ?? ?? ?? ?? C6 44 24 ?? ?? 88 74 24 ?? 60", "2.06", ""},
		{"E8 $$ $$ $$ $$ E9 $$ $$ $$ $$ 88 04 24 88 1C 24 C7 44 24 ?? ?? ?? ?? 9C E8", "2.07", ""},
		{"9C E8 $$ $$ $$ $$ E8 $$ $$ $$ $$ C7 44 24 ?? ?? ?? ?? ?? E9 $$ $$ $$ $$ E8 $$ $$ $$ $$ C7 44 24 ?? ?? ?? ?? ?? 52 60 68", "2.12-2.13", ""},
		{"9C 9C C7 44 24 ?? ?? ?? ?? ?? 9C C7 44 24 ?? ?? ?? ?? ?? 9C 52 8D 64 24 ?? E9", "2.12-2.13", ""},
		{"68 ?? ?? ?? ?? E8 $$ $$ $$ $$ 41 57 41 50 44 8A C3 50 41 0F 96 C0 57 41 51 48 C7 C7", "3.0X", ""},
		{"9C E9", "2.X", ""},
		{"9C FF", "2.X", ""},
	}

	epOffset, ok := img.RVAToOffset(img.EntryPoint)
	if !ok || int(epOffset)+20 > len(img.Raw) {
		return DetectResult{}
	}

	for _, ep := range epPatterns {
		pattern := parseHexPatternWithWildcard(ep.pattern)
		if matchesAtOffset(img.Raw, pattern, int(epOffset)) {
			return DetectResult{
				Detected: true,
				Version:  ep.version,
				Options:  ep.options,
			}
		}
	}

	return DetectResult{}
}

func detectByDeepScan(img *pe.Image) DetectResult {
	epOffset, ok := img.RVAToOffset(img.EntryPoint)
	if !ok || int(epOffset)+1000 > len(img.Raw) {
		return DetectResult{}
	}

	vmOpsCount := 0
	instructionCount := 0
	offset := int(epOffset)
	foundFreshExit := false

	for instructionCount < 1000 && offset < len(img.Raw)-15 {
		opcode := img.Raw[offset]

		if offset+6 < len(img.Raw) && opcode == 0x8B && offset+2 < len(img.Raw) {
			modrm := img.Raw[offset+1]
			sib := img.Raw[offset+2]
			if (modrm == 0x14 || modrm == 0x1C || modrm == 0x0C) && sib == 0x85 {
				break
			}
		}

		if opcode == 0xC3 || opcode == 0xC2 {
			if instructionCount < 200 {
				foundFreshExit = true
			}
			break
		}

		if opcode == 0xFF && offset+1 < len(img.Raw) {
			modrm := img.Raw[offset+1]
			reg := (modrm >> 3) & 7
			if reg == 4 && (modrm&0xC0) == 0xC0 {
				foundFreshExit = true
				break
			}
			if reg == 2 {
				break
			}
		}

		instrSize := analyzeVMInstruction(img.Raw[offset:], &vmOpsCount)
		if instrSize > 0 {
			offset += instrSize
		} else {
			offset++
		}
		instructionCount++
	}

	if vmOpsCount > 10 && instructionCount < 200 {
		version := "old"
		if foundFreshExit {
			version = "new"
		}
		return DetectResult{
			Detected: true,
			Version:  version,
			Options:  "DS",
		}
	}

	return DetectResult{}
}

func analyzeVMInstruction(data []byte, vmOpsCount *int) int {
	if len(data) < 2 {
		return 0
	}

	opcode := data[0]

	switch opcode {
	case 0x9C, 0x9D, 0x60, 0x61, 0xF8, 0xF9, 0xF5:
		*vmOpsCount++
		return 1

	case 0xF6, 0xF7:
		modrm := data[1]
		reg := (modrm >> 3) & 7
		if reg == 2 || reg == 3 {
			*vmOpsCount++
		}
		return estimateModRMLength(data)

	case 0xD0, 0xD1, 0xD2, 0xD3, 0xC0, 0xC1:
		*vmOpsCount++
		if opcode == 0xC0 || opcode == 0xC1 {
			return estimateModRMLength(data) + 1
		}
		return estimateModRMLength(data)

	case 0x0F:
		op2 := data[1]
		switch {
		case op2 == 0xA4 || op2 == 0xA5 || op2 == 0xAC || op2 == 0xAD || op2 == 0xB6 || op2 == 0xB7 || op2 == 0xBE || op2 == 0xBF:
			*vmOpsCount++
			return 3
		case op2 == 0xC8 || (op2 >= 0xC8 && op2 <= 0xCF):
			*vmOpsCount++
			return 2
		case op2 >= 0x80 && op2 <= 0x8F:
			return 6
		default:
			return 3
		}

	case 0xE8, 0xE9:
		return 5
	case 0xEB:
		return 2
	case 0x68:
		return 5
	case 0x6A:
		return 2
	case 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57,
		0x58, 0x59, 0x5A, 0x5B, 0x5C, 0x5D, 0x5E, 0x5F:
		return 1
	case 0xB8, 0xB9, 0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF:
		return 5
	case 0x8B, 0x89, 0x8D, 0x31, 0x33, 0x29, 0x01, 0x03, 0x21, 0x23, 0x09, 0x0B:
		return estimateModRMLength(data)
	case 0x81:
		return estimateModRMLength(data) + 4
	case 0x83:
		return estimateModRMLength(data) + 1
	case 0xC7:
		return estimateModRMLength(data) + 4
	case 0xC6:
		return estimateModRMLength(data) + 1
	}

	if opcode >= 0x70 && opcode <= 0x7F {
		return 2
	}
	return 1
}

func estimateModRMLength(data []byte) int {
	if len(data) < 2 {
		return 1
	}
	modrm := data[1]
	mod := (modrm >> 6) & 3
	rm := modrm & 7

	switch mod {
	case 0:
		if rm == 4 {
			return 3
		}
		if rm == 5 {
			return 6
		}
		return 2
	case 1:
		if rm == 4 {
			return 4
		}
		return 3
	case 2:
		if rm == 4 {
			return 7
		}
		return 6
	case 3:
		return 2
	}
	return 2
}

func checkPackedVariant(img *pe.Image, result DetectResult) DetectResult {
	// Count distinct KERNEL32.dll import descriptors if available from raw IDT.
	kernel32Count := countImportDescriptors(img, "KERNEL32.dll")
	if kernel32Count >= 2 && img.Is64 {
		pattern := parseHexPattern(
			"4D 5A ?? 00 ?? 00 00 00 04 00 ?? 00 FF FF 00 00 " +
				"B8 00 00 00 00 00 00 00 40 00 ?? 00 00 00 00 00 " +
				"00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 " +
				"00 00 00 00 00 00 00 00 00 00 00 00 80 00 00 00 " +
				"?? ?? ?? 0E ?? B4 09 CD 21 B8 01 4C CD",
		)
		if len(img.Raw) >= len(pattern) && matchesAtOffset(img.Raw, pattern, 0) {
			result.Detected = true
			appendOption(&result, "Packed")
		}
	}
	return result
}

func countImportDescriptors(img *pe.Image, dllName string) int {
	impRVA := img.DataDirs[pe.DirImport].RVA
	if impRVA == 0 {
		return 0
	}
	impOff, ok := img.RVAToOffset(impRVA)
	if !ok {
		return 0
	}
	count := 0
	off := int(impOff)
	for off+20 <= len(img.Raw) {
		nameRVA := binary.LittleEndian.Uint32(img.Raw[off+12 : off+16])
		if nameRVA == 0 {
			break
		}
		if name, ok := img.ReadCStringRVA(nameRVA, 256); ok && strings.EqualFold(name, dllName) {
			count++
		}
		off += 20
	}
	return count
}

func detectVMP2Heuristic(img *pe.Image) bool {
	nSections := len(img.Sections)
	if nSections <= 7 {
		return false
	}

	nCount := 5
	resourceIdx := getResourceSection(img)
	relocIdx := getRelocsSection(img)

	if resourceIdx > nSections-nCount {
		nCount++
	}
	if relocIdx > nSections-nCount {
		nCount++
	}

	detectCount := 0
	lastVMPSection := -1

	for i := nSections - nCount; i < nSections; i++ {
		if i < 0 || i == resourceIdx || i == relocIdx {
			continue
		}
		s := img.Sections[i]
		if s.SizeOfRawData == 0 && s.PointerToRawData == 0 {
			detectCount++
		}
		if s.SizeOfRawData != 0 && s.PointerToRawData != 0 {
			lastVMPSection = i
		}
	}

	if detectCount < 3 || lastVMPSection == -1 {
		return false
	}
	if getEntryPointSection(img) != lastVMPSection {
		return false
	}

	s := img.Sections[lastVMPSection]
	if s.Characteristics == 0xE0000060 {
		end := uint64(s.PointerToRawData) + uint64(s.SizeOfRawData)
		if end <= uint64(len(img.Raw)) {
			if calculateEntropy(img.Raw[s.PointerToRawData:end]) > 7.6 {
				return true
			}
		}
	} else if s.Characteristics == 0x60000060 {
		return true
	}

	return false
}

func parseHexPattern(s string) []byte {
	return parseHexPatternWithWildcard(s)
}

func parseHexPatternWithWildcard(s string) []byte {
	fields := strings.Fields(s)
	pattern := make([]byte, 0, len(fields))
	for _, f := range fields {
		if f == "??" || f == "$$" {
			pattern = append(pattern, 0xFF)
		} else {
			var b byte
			fmt.Sscanf(f, "%x", &b)
			pattern = append(pattern, b)
		}
	}
	return pattern
}

func findPattern(data, pattern []byte) int {
	if len(pattern) == 0 || len(data) < len(pattern) {
		return -1
	}

	firstNonWild := -1
	for i, b := range pattern {
		if b != 0xFF {
			firstNonWild = i
			break
		}
	}
	if firstNonWild == -1 {
		return 0
	}

	anchor := pattern[firstNonWild]
	limit := len(data) - len(pattern)

	for i := 0; i <= limit; i++ {
		if data[i+firstNonWild] != anchor {
			continue
		}
		match := true
		for j, pb := range pattern {
			if pb != 0xFF && data[i+j] != pb {
				match = false
				break
			}
		}
		if match {
			return i
		}
	}
	return -1
}

func matchesAtOffset(data, pattern []byte, offset int) bool {
	if offset < 0 || offset+len(pattern) > len(data) {
		return false
	}
	for j, pb := range pattern {
		if pb != 0xFF && data[offset+j] != pb {
			return false
		}
	}
	return true
}

func calculateEntropy(data []byte) float64 {
	if len(data) == 0 {
		return 0.0
	}
	var freq [256]int
	for _, b := range data {
		freq[b]++
	}
	entropy := 0.0
	dataLen := float64(len(data))
	for _, count := range freq {
		if count == 0 {
			continue
		}
		p := float64(count) / dataLen
		entropy -= p * math.Log2(p)
	}
	return entropy
}
