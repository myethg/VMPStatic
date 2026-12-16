package pe

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
)

const (
	rawDir       = "/home/mye/vmp_samples/raw"
	protectedDir = "/home/mye/vmp_samples/protected"
	manifestPath = "/home/mye/vmp_samples/manifest.json"
)

type manifestDoc struct {
	Samples []manifestSample `json:"samples"`
}

type manifestSample struct {
	ID              string   `json:"id"`
	Arch            string   `json:"arch"`
	RawPath         string   `json:"raw_path"`
	ProtectedPath   string   `json:"protected_path"`
	VMPOptionsInt   int      `json:"vmp_options_int"`
	VMPOptionsFlags []string `json:"vmp_options_flags"`
	VMPSectionName  string   `json:"vmp_section_name"`
	RawPE           struct {
		ImageBase     string                       `json:"image_base"`
		OEPRVA        string                       `json:"oep_rva"`
		ImportCount   int                          `json:"import_count"`
		ImportsDetail map[string][]json.RawMessage `json:"imports_detail"`
	} `json:"raw_pe"`
	ProtectedPE struct {
		ImageBase     string                       `json:"image_base"`
		OEPRVA        string                       `json:"oep_rva"`
		ImportCount   int                          `json:"import_count"`
		ImportsDetail map[string][]json.RawMessage `json:"imports_detail"`
	} `json:"protected_pe"`
}

func parseHexU64(t *testing.T, s string) uint64 {
	t.Helper()
	s = strings.TrimPrefix(strings.ToLower(strings.TrimSpace(s)), "0x")
	v, err := strconv.ParseUint(s, 16, 64)
	if err != nil {
		t.Fatalf("parseHexU64(%q): %v", s, err)
	}
	return v
}

func loadManifest(t *testing.T) manifestDoc {
	t.Helper()
	data, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Skipf("manifest not available at %s: %v", manifestPath, err)
	}
	var doc manifestDoc
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatalf("unmarshal manifest: %v", err)
	}
	return doc
}

func TestAlignUp(t *testing.T) {
	cases := [][3]uint32{
		{0, 0x200, 0},
		{1, 0x200, 0x200},
		{0x200, 0x200, 0x200},
		{0x201, 0x200, 0x400},
		{0x1234, 0x1000, 0x2000},
		{0x55, 0, 0x55},
	}
	var img Image
	for _, tc := range cases {
		if got := AlignUp(tc[0], tc[1]); got != tc[2] {
			t.Errorf("AlignUp(0x%X, 0x%X) = 0x%X, want 0x%X", tc[0], tc[1], got, tc[2])
		}
		if got := img.AlignUp(tc[0], tc[1]); got != tc[2] {
			t.Errorf("img.AlignUp(0x%X, 0x%X) = 0x%X, want 0x%X", tc[0], tc[1], got, tc[2])
		}
	}
}

func TestParseRawAndProtectedSamples(t *testing.T) {
	doc := loadManifest(t)
	if len(doc.Samples) == 0 {
		t.Fatal("manifest has no samples")
	}

	testedRaw := make(map[string]bool)
	for _, s := range doc.Samples {
		// Validate raw PE
		if !testedRaw[s.RawPath] {
			testedRaw[s.RawPath] = true
			t.Run("raw/"+filepath.Base(s.RawPath), func(t *testing.T) {
				raw, err := os.ReadFile(s.RawPath)
				if err != nil {
					t.Fatalf("read raw: %v", err)
				}
				img, err := Parse(raw)
				if err != nil {
					t.Fatalf("Parse raw: %v", err)
				}
				wantIs64 := s.Arch == "x64"
				if img.Is64 != wantIs64 {
					t.Errorf("Is64 = %v, want %v", img.Is64, wantIs64)
				}
				if wantPtr := map[bool]int{true: 8, false: 4}[wantIs64]; img.PtrSize() != wantPtr {
					t.Errorf("PtrSize() = %d, want %d", img.PtrSize(), wantPtr)
				}
				if wantBase := parseHexU64(t, s.RawPE.ImageBase); img.ImageBase != wantBase {
					t.Errorf("ImageBase = 0x%X, want 0x%X", img.ImageBase, wantBase)
				}
				if wantEP := uint32(parseHexU64(t, s.RawPE.OEPRVA)); img.EntryPoint != wantEP {
					t.Errorf("EntryPoint = 0x%X, want 0x%X", img.EntryPoint, wantEP)
				}
				if !bytes.Equal(img.Raw, raw) {
					t.Errorf("img.Raw does not preserve untouched raw bytes")
				}
				if !img.InImage(img.ImageBase + uint64(img.EntryPoint)) {
					t.Errorf("EntryPoint VA not InImage")
				}
				if img.SectionOfVA(img.ImageBase+uint64(img.EntryPoint)) < 0 {
					t.Errorf("SectionOfVA(EP) = -1")
				}
				if _, ok := img.RVAToOffset(img.EntryPoint); !ok {
					t.Errorf("RVAToOffset(EP) failed on raw sample")
				}

				// Verify ParseImports count matches manifest ground truth.
				if len(img.Imports) != s.RawPE.ImportCount {
					t.Errorf("len(Imports) = %d, want %d", len(img.Imports), s.RawPE.ImportCount)
				}
				// Verify Raw sample is NOT falsely classified as VMP.
				info := img.ClassifyVMP()
				if len(info.VMPIndices) != 0 || info.HasPacker || info.HasImportProt {
					t.Errorf("raw sample falsely classified as VMP: %+v", info)
				}
			})
		}

		// Validate protected PE
		t.Run("prot/"+s.ID, func(t *testing.T) {
			raw, err := os.ReadFile(s.ProtectedPath)
			if err != nil {
				t.Fatalf("read protected: %v", err)
			}
			img, err := Parse(raw)
			if err != nil {
				t.Fatalf("Parse protected: %v", err)
			}
			wantIs64 := s.Arch == "x64"
			if img.Is64 != wantIs64 {
				t.Errorf("Is64 = %v, want %v", img.Is64, wantIs64)
			}
			if wantBase := parseHexU64(t, s.ProtectedPE.ImageBase); img.ImageBase != wantBase {
				t.Errorf("ImageBase = 0x%X, want 0x%X", img.ImageBase, wantBase)
			}
			if wantEP := uint32(parseHexU64(t, s.ProtectedPE.OEPRVA)); img.EntryPoint != wantEP {
				t.Errorf("EntryPoint = 0x%X, want 0x%X", img.EntryPoint, wantEP)
			}
			if len(img.Imports) != s.ProtectedPE.ImportCount {
				t.Errorf("len(Imports) = %d, want %d", len(img.Imports), s.ProtectedPE.ImportCount)
			}

			// Verify ClassifyVMP accuracy across all 20 samples (including renamed/randomized 18, 19, 20!).
			info := img.ClassifyVMP()
			if len(info.VMPIndices) == 0 {
				t.Fatalf("ClassifyVMP missed VMP sections on %s (sections=%v)", s.ID, sectionNames(img))
			}

			hasPackOpt := (s.VMPOptionsInt & 0x100) != 0
			hasImpOpt := (s.VMPOptionsInt & 0x200) != 0

			if info.HasPacker != hasPackOpt {
				t.Errorf("HasPacker = %v, want %v (opts=0x%X, info=%+v)", info.HasPacker, hasPackOpt, s.VMPOptionsInt, info)
			}
			if info.HasImportProt != hasImpOpt {
				t.Errorf("HasImportProt = %v, want %v (opts=0x%X, info=%+v)", info.HasImportProt, hasImpOpt, s.VMPOptionsInt, info)
			}
			if info.VMPCodeIdx < 0 {
				t.Errorf("VMPCodeIdx = -1, want valid section index (info=%+v)", info)
			}
			if hasPackOpt || hasImpOpt {
				if info.VMPLoaderIdx < 0 {
					t.Errorf("VMPLoaderIdx = -1 on packed/imp-prot sample (info=%+v)", info)
				} else if epIdx := img.SectionOfRVA(img.EntryPoint); info.VMPLoaderIdx != epIdx {
					t.Errorf("VMPLoaderIdx = %d, want epSec %d", info.VMPLoaderIdx, epIdx)
				}
			} else {
				// Virt-only samples (15, 16): EP stays in .text, VMPLoaderIdx should be -1
				if info.VMPLoaderIdx != -1 {
					t.Errorf("VMPLoaderIdx = %d on virt-only sample, want -1", info.VMPLoaderIdx)
				}
			}

			// Verify OrigIndices and VMPIndices partition all sections cleanly without duplicates.
			seen := make(map[int]bool)
			for _, idx := range info.VMPIndices {
				if seen[idx] {
					t.Errorf("duplicate index %d in VMPIndices", idx)
				}
				seen[idx] = true
			}
			for _, idx := range info.OrigIndices {
				if seen[idx] {
					t.Errorf("index %d in both VMPIndices and OrigIndices", idx)
				}
				seen[idx] = true
			}
			if len(seen) != len(img.Sections) {
				t.Errorf("VMPIndices+OrigIndices cover %d/%d sections", len(seen), len(img.Sections))
			}

			// Specific checks on renamed/randomized section samples 18, 19, 20!
			switch s.ID {
			case "18_pack_virt_c100_nasm_x64":
				got := idxNames(img, info.VMPIndices)
				want := []string{".sec0", ".sec1", ".sec2"}
				if !equalStrings(got, want) {
					t.Errorf("sample 18 VMP sections = %v, want %v", got, want)
				}
				if img.Sections[info.VMPCodeIdx].Name != ".sec0" || img.Sections[info.VMPLoaderIdx].Name != ".sec2" {
					t.Errorf("sample 18 code=%q loader=%q, want .sec0/.sec2",
						img.Sections[info.VMPCodeIdx].Name, img.Sections[info.VMPLoaderIdx].Name)
				}
			case "19_pack_ultra_go_x86":
				got := idxNames(img, info.VMPIndices)
				want := []string{".abc0", ".abc1", ".abc2", ".abc3"}
				if !equalStrings(got, want) {
					t.Errorf("sample 19 VMP sections = %v, want %v", got, want)
				}
				if img.Sections[info.VMPCodeIdx].Name != ".abc1" || img.Sections[info.VMPLoaderIdx].Name != ".abc3" {
					t.Errorf("sample 19 code=%q loader=%q, want .abc1/.abc3",
						img.Sections[info.VMPCodeIdx].Name, img.Sections[info.VMPLoaderIdx].Name)
				}
			case "20_pack_randsec_masm_x86":
				got := idxNames(img, info.VMPIndices)
				want := []string{".qvizg", ".pap79", ".ompsd"}
				if !equalStrings(got, want) {
					t.Errorf("sample 20 VMP sections = %v, want %v", got, want)
				}
				if img.Sections[info.VMPCodeIdx].Name != ".qvizg" || img.Sections[info.VMPLoaderIdx].Name != ".ompsd" {
					t.Errorf("sample 20 code=%q loader=%q, want .qvizg/.ompsd",
						img.Sections[info.VMPCodeIdx].Name, img.Sections[info.VMPLoaderIdx].Name)
				}
			}
		})
	}
}

func TestReadWriteCloneAndAppendSection(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join(rawDir, "nasm_win32_x64.exe"))
	if err != nil {
		t.Skipf("sample missing: %v", err)
	}
	img, err := Parse(raw)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}

	cp := img.Clone()
	va := img.ImageBase + 0x1000

	// Test Read/Write U8/U16/U32/U64 using VA, ensuring Clone isolation.
	origU64, ok := img.ReadU64(va)
	if !ok {
		t.Fatal("ReadU64(va) failed")
	}
	if !cp.WriteU64(va, 0x1122334455667788) {
		t.Fatal("WriteU64 failed")
	}
	if got, ok := cp.ReadU64(va); !ok || got != 0x1122334455667788 {
		t.Fatalf("ReadU64 after WriteU64 = 0x%X, %v", got, ok)
	}
	if got, _ := img.ReadU64(va); got != origU64 {
		t.Fatal("Clone mutation leaked into original Image")
	}

	if !cp.WriteU32(va, 0xAABBCCDD) {
		t.Fatal("WriteU32 failed")
	}
	if got, ok := cp.ReadU32(va); !ok || got != 0xAABBCCDD {
		t.Fatalf("ReadU32 = 0x%X, %v", got, ok)
	}
	if !cp.WriteU16(va, 0xBEEF) {
		t.Fatal("WriteU16 failed")
	}
	if got, ok := cp.ReadU16(va); !ok || got != 0xBEEF {
		t.Fatalf("ReadU16 = 0x%X, %v", got, ok)
	}
	if !cp.WriteU8(va, 0x90) {
		t.Fatal("WriteU8 failed")
	}
	if got, ok := cp.ReadU8(va); !ok || got != 0x90 {
		t.Fatalf("ReadU8 = 0x%X, %v", got, ok)
	}

	// Out-of-bounds checks
	if _, ok := cp.ReadU32(0x100); ok {
		t.Error("ReadU32 below ImageBase should fail")
	}
	if cp.WriteU64(cp.ImageBase+uint64(cp.SizeOfImage)-4, 1) {
		t.Error("WriteU64 crossing end of image should fail")
	}

	// AppendSection + ReadBytesRVA + WriteBytesRVA + ReadCStringRVA
	payload := []byte("KERNEL32.dll\x00VirtualAlloc\x00")
	rva, idx := cp.AppendSection(".vmpiat", payload, SCN_CNT_INIT_DATA|SCN_MEM_READ|SCN_MEM_WRITE)
	if idx != len(cp.Sections)-1 {
		t.Fatalf("AppendSection idx = %d, want %d", idx, len(cp.Sections)-1)
	}
	if rva%cp.SectionAlign != 0 {
		t.Errorf("AppendSection RVA 0x%X not aligned to 0x%X", rva, cp.SectionAlign)
	}
	if s, ok := cp.ReadCStringRVA(rva, 64); !ok || s != "KERNEL32.dll" {
		t.Errorf("ReadCStringRVA = %q, %v; want KERNEL32.dll", s, ok)
	}
	if got, ok := cp.ReadBytesRVA(rva, uint32(len(payload))); !ok || !bytes.Equal(got, payload) {
		t.Errorf("ReadBytesRVA mismatch: ok=%v got=%q", ok, got)
	}
	if !cp.WriteBytesRVA(rva, []byte("USER32.dll\x00")) {
		t.Fatal("WriteBytesRVA failed")
	}
	if s, ok := cp.ReadCStringRVA(rva, 64); !ok || s != "USER32.dll" {
		t.Errorf("ReadCStringRVA after WriteBytesRVA = %q, %v", s, ok)
	}
}

func TestSerializeRoundTripAllRawSamples(t *testing.T) {
	entries, err := os.ReadDir(rawDir)
	if err != nil {
		t.Skipf("rawDir missing: %v", err)
	}
	for _, ent := range entries {
		if !strings.HasSuffix(strings.ToLower(ent.Name()), ".exe") {
			continue
		}
		t.Run(ent.Name(), func(t *testing.T) {
			path := filepath.Join(rawDir, ent.Name())
			raw, err := os.ReadFile(path)
			if err != nil {
				t.Fatalf("read: %v", err)
			}
			img, err := Parse(raw)
			if err != nil {
				t.Fatalf("Parse: %v", err)
			}
			out, err := img.Serialize(RebuildOptions{})
			if err != nil {
				t.Fatalf("Serialize: %v", err)
			}
			re, err := Parse(out)
			if err != nil {
				t.Fatalf("re-Parse serialized PE: %v", err)
			}
			if re.Is64 != img.Is64 || re.ImageBase != img.ImageBase || re.EntryPoint != img.EntryPoint {
				t.Errorf("header mismatch after round-trip: got (64=%v base=0x%X ep=0x%X), want (64=%v base=0x%X ep=0x%X)",
					re.Is64, re.ImageBase, re.EntryPoint, img.Is64, img.ImageBase, img.EntryPoint)
			}
			if len(re.Sections) != len(img.Sections) {
				t.Fatalf("section count = %d, want %d", len(re.Sections), len(img.Sections))
			}
			if len(re.Imports) != len(img.Imports) {
				t.Errorf("import count = %d, want %d", len(re.Imports), len(img.Imports))
			}
			// Check preserved data directories (Resource, Exception, TLS, LoadConfig, Import, IAT, BaseReloc).
			for _, d := range []int{DirImport, DirResource, DirException, DirBaseReloc, DirTLS, DirLoadConfig, DirIAT} {
				if re.DataDirs[d] != img.DataDirs[d] {
					t.Errorf("DataDirs[%d] = %+v, want %+v", d, re.DataDirs[d], img.DataDirs[d])
				}
			}
			// BoundImp and Security must be zeroed.
			if re.DataDirs[DirBoundImp] != (DataDir{}) || re.DataDirs[DirSecurity] != (DataDir{}) {
				t.Errorf("DirBoundImp/DirSecurity not cleared: %+v %+v", re.DataDirs[DirBoundImp], re.DataDirs[DirSecurity])
			}
			// CheckSum must be zeroed.
			csum := binary.LittleEndian.Uint32(out[re.OptHeaderOff+64 : re.OptHeaderOff+68])
			if csum != 0 {
				t.Errorf("CheckSum = 0x%X, want 0", csum)
			}
			// Section disk alignment & virtual byte fidelity.
			for i, s := range re.Sections {
				if s.SizeOfRawData%re.FileAlign != 0 {
					t.Errorf("sec[%d] %s SizeOfRawData 0x%X not aligned to FileAlign 0x%X", i, s.Name, s.SizeOfRawData, re.FileAlign)
				}
				if s.PointerToRawData%re.FileAlign != 0 {
					t.Errorf("sec[%d] %s PointerToRawData 0x%X not aligned to FileAlign 0x%X", i, s.Name, s.PointerToRawData, re.FileAlign)
				}
				vsz := img.Sections[i].VirtualSize
				if vsz > 0 && uint64(s.VirtualAddress)+uint64(vsz) <= uint64(len(img.Mem)) {
					origBytes, _ := img.ReadBytesRVA(s.VirtualAddress, vsz)
					reBytes, ok := re.ReadBytesRVA(s.VirtualAddress, vsz)
					if !ok || !bytes.Equal(origBytes, reBytes) {
						t.Errorf("sec[%d] %s virtual content mismatch after round-trip", i, s.Name)
					}
				}
			}
		})
	}
}

func TestSerializeStripVMPAndRelocMerging(t *testing.T) {
	// 1. Test stripping VMP sections + merging AddRelocs on x86 IAT-only sample (has real .text/.data relocs!).
	t.Run("strip_and_merge_relocs_x86", func(t *testing.T) {
		raw, err := os.ReadFile(filepath.Join(protectedDir, "12_iat_only_nasm_x86.exe"))
		if err != nil {
			t.Skipf("sample 12 missing: %v", err)
		}
		img, err := Parse(raw)
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		info := img.ClassifyVMP()
		if len(info.VMPIndices) != 3 {
			t.Fatalf("expected 3 VMP sections on sample 12, got %v", idxNames(img, info.VMPIndices))
		}

		// Pretend we patched .text and added .vmpiat + new x86 HIGHLOW relocs.
		img.EntryPoint = 0x11C0
		added := []RelocFixup{
			{RVA: 0x1012, Type: 3},
			{RVA: 0x1055, Type: 3},
			{RVA: 0x1012, Type: 3}, // intentional duplicate to test dedup
			{RVA: 0x2004, Type: 3}, // different page to test sorting
		}
		out, err := img.Serialize(RebuildOptions{
			StripVMPIndices:           info.VMPIndices,
			AddRelocs:                 added,
			ClearDynamicBaseIfNoReloc: true,
		})
		if err != nil {
			t.Fatalf("Serialize: %v", err)
		}
		// File size should shrink dramatically (8.4 MB -> < 16 KB!).
		if len(out) > 32768 {
			t.Errorf("stripped PE still too large: %d bytes", len(out))
		}
		re, err := Parse(out)
		if err != nil {
			t.Fatalf("re-Parse: %v", err)
		}
		if re.EntryPoint != 0x11C0 {
			t.Errorf("EP = 0x%X, want 0x11C0", re.EntryPoint)
		}
		// .rsrc must be preserved!
		if re.DataDirs[DirResource].RVA == 0 || re.DataDirs[DirResource].Size == 0 {
			t.Errorf("DirResource was lost on strip: %+v", re.DataDirs[DirResource])
		}
		// .reloc must exist, contain original .text/.data relocs (15) + 3 new unique relocs, and ZERO stripped VMP relocs!
		if re.DataDirs[DirBaseReloc].RVA == 0 || re.DataDirs[DirBaseReloc].Size == 0 {
			t.Fatalf("DirBaseReloc missing after merge")
		}
		if (re.DllChars & DllCharDynamicBase) == 0 {
			t.Errorf("DllCharDynamicBase unexpectedly cleared despite valid .reloc")
		}
		parsedRelocs := parseRelocs(re, re.DataDirs[DirBaseReloc].RVA, re.DataDirs[DirBaseReloc].Size)
		relSet := make(map[uint32]uint8)
		for i, r := range parsedRelocs {
			if i > 0 && r.RVA < parsedRelocs[i-1].RVA {
				t.Errorf("relocs not sorted at %d: 0x%X < 0x%X", i, r.RVA, parsedRelocs[i-1].RVA)
			}
			if _, dup := relSet[r.RVA]; dup {
				t.Errorf("duplicate reloc RVA 0x%X", r.RVA)
			}
			relSet[r.RVA] = r.Type
			// None should target the stripped VMP range [0x6000..0x816000).
			if r.RVA >= 0x6000 && r.RVA < 0x817000 {
				t.Errorf("reloc RVA 0x%X still targets stripped VMP section", r.RVA)
			}
		}
		for _, want := range []uint32{0x1012, 0x1055, 0x2004} {
			if relSet[want] != 3 {
				t.Errorf("merged reloc 0x%X missing or wrong type (%d)", want, relSet[want])
			}
		}
	})

	// 2. Test stripping VMP sections on a packed binary where all existing relocs pointed into .vmp2:
	//    must NOT emit a partial .reloc from AddRelocs alone, and MUST clear DllCharDynamicBase!
	t.Run("clear_dynamic_base_when_no_orig_relocs_survive", func(t *testing.T) {
		raw, err := os.ReadFile(filepath.Join(protectedDir, "09_pack_iat_nasm_x86.exe"))
		if err != nil {
			t.Skipf("sample 09 missing: %v", err)
		}
		img, err := Parse(raw)
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		info := img.ClassifyVMP()
		if (img.DllChars & DllCharDynamicBase) == 0 {
			t.Fatalf("expected DllCharDynamicBase set on input sample 09")
		}
		out, err := img.Serialize(RebuildOptions{
			StripVMPIndices:           info.VMPIndices,
			AddRelocs:                 []RelocFixup{{RVA: 0x1020, Type: 3}},
			ClearDynamicBaseIfNoReloc: true,
		})
		if err != nil {
			t.Fatalf("Serialize: %v", err)
		}
		re, err := Parse(out)
		if err != nil {
			t.Fatalf("re-Parse: %v", err)
		}
		if re.DataDirs[DirBaseReloc] != (DataDir{}) {
			t.Errorf("DirBaseReloc should be cleared when no original relocs survive, got %+v", re.DataDirs[DirBaseReloc])
		}
		if (re.DllChars & DllCharDynamicBase) != 0 {
			t.Errorf("DllCharDynamicBase should be cleared when .reloc is empty, got 0x%04X", re.DllChars)
		}
	})

	// 3. Test appending a brand-new .reloc section when ClearDynamicBaseIfNoReloc is false and AddRelocs is supplied
	//    on a binary with no existing .reloc section.
	t.Run("append_new_reloc_section", func(t *testing.T) {
		raw, err := os.ReadFile(filepath.Join(rawDir, "masm_gui_x86.exe"))
		if err != nil {
			t.Skipf("masm_gui_x86.exe missing: %v", err)
		}
		img, err := Parse(raw)
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		if img.DataDirs[DirBaseReloc].RVA != 0 {
			t.Fatalf("expected no .reloc on masm_gui_x86.exe")
		}
		out, err := img.Serialize(RebuildOptions{
			AddRelocs:                 []RelocFixup{{RVA: 0x1010, Type: 3}, {RVA: 0x1030, Type: 3}},
			ClearDynamicBaseIfNoReloc: false,
		})
		if err != nil {
			t.Fatalf("Serialize: %v", err)
		}
		re, err := Parse(out)
		if err != nil {
			t.Fatalf("re-Parse: %v", err)
		}
		if re.DataDirs[DirBaseReloc].RVA == 0 || re.DataDirs[DirBaseReloc].Size == 0 {
			t.Fatalf("expected appended .reloc section, got %+v", re.DataDirs[DirBaseReloc])
		}
		if re.Sections[len(re.Sections)-1].Name != ".reloc" {
			t.Errorf("last section = %q, want .reloc", re.Sections[len(re.Sections)-1].Name)
		}
		got := parseRelocs(re, re.DataDirs[DirBaseReloc].RVA, re.DataDirs[DirBaseReloc].Size)
		if len(got) != 2 || got[0].RVA != 0x1010 || got[1].RVA != 0x1030 {
			t.Errorf("unexpected appended relocs: %+v", got)
		}
	})
}

func TestParseImportsFirstThunkFallbackAndOrdinals(t *testing.T) {
	// Synthesize a minimal PE32+ image with an import descriptor that has OFT == 0 (FirstThunk fallback)
	// and mixes a by-name entry with a by-ordinal entry.
	raw, err := os.ReadFile(filepath.Join(rawDir, "nasm_win32_x64.exe"))
	if err != nil {
		t.Skipf("sample missing: %v", err)
	}
	img, err := Parse(raw)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}

	// Build custom import section data at appended RVA.
	var buf [0x200]byte
	rva, _ := img.AppendSection(".vmpiat", buf[:], SCN_CNT_INIT_DATA|SCN_MEM_READ|SCN_MEM_WRITE)

	// Layout inside .vmpiat:
	// +0x00: IDT[0] (20 bytes) with OFT=0, Name=+0x60, FT=+0x40
	// +0x14: IDT[1] null terminator (20 bytes)
	// +0x40: FT[0] -> Hint/Name at +0x80 ("TestFunc", Hint=7)
	// +0x48: FT[1] -> Ordinal 42 (1<<63 | 42)
	// +0x50: FT[2] -> 0
	// +0x60: "CUSTOM.dll\x00"
	// +0x80: uint16(7), "TestFunc\x00"
	img.WriteU32(img.ImageBase+uint64(rva+0x00), 0)        // OFT = 0
	img.WriteU32(img.ImageBase+uint64(rva+0x0C), rva+0x60) // Name RVA
	img.WriteU32(img.ImageBase+uint64(rva+0x10), rva+0x40) // FT RVA

	img.WriteU64(img.ImageBase+uint64(rva+0x40), uint64(rva+0x80))
	img.WriteU64(img.ImageBase+uint64(rva+0x48), (1<<63)|42)
	img.WriteU64(img.ImageBase+uint64(rva+0x50), 0)

	img.WriteBytesRVA(rva+0x60, []byte("CUSTOM.dll\x00"))
	img.WriteU16(img.ImageBase+uint64(rva+0x80), 7)
	img.WriteBytesRVA(rva+0x82, []byte("TestFunc\x00"))

	img.DataDirs[DirImport] = DataDir{RVA: rva, Size: 40}
	imps := img.ParseImports()
	if len(imps) != 2 {
		t.Fatalf("ParseImports() len = %d, want 2 (%+v)", len(imps), imps)
	}
	if imps[0].DLL != "CUSTOM.dll" || imps[0].Name != "TestFunc" || imps[0].Hint != 7 || imps[0].ByOrdinal || imps[0].IATRVA != rva+0x40 || imps[0].INTRVA != 0 {
		t.Errorf("imps[0] = %+v", imps[0])
	}
	if imps[1].DLL != "CUSTOM.dll" || !imps[1].ByOrdinal || imps[1].Ordinal != 42 || imps[1].Name != "" || imps[1].IATRVA != rva+0x48 {
		t.Errorf("imps[1] = %+v", imps[1])
	}
}

func sectionNames(img *Image) []string {
	out := make([]string, len(img.Sections))
	for i, s := range img.Sections {
		out[i] = s.Name
	}
	return out
}

func idxNames(img *Image, idxs []int) []string {
	out := make([]string, len(idxs))
	for i, idx := range idxs {
		out[i] = img.Sections[idx].Name
	}
	sort.Strings(out)
	return out
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	ac := append([]string(nil), a...)
	bc := append([]string(nil), b...)
	sort.Strings(ac)
	sort.Strings(bc)
	for i := range ac {
		if ac[i] != bc[i] {
			return false
		}
	}
	return true
}
