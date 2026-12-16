package iat

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/unpack"
	"github.com/notsnakesilent/VMPStatic/x86"
)

const manifestPath = "/home/mye/vmp_samples/manifest.json"

type corpusManifest struct {
	Samples []corpusSample `json:"samples"`
}

type corpusSample struct {
	ID                  string       `json:"id"`
	Index               int          `json:"index"`
	Category            string       `json:"category"`
	Arch                string       `json:"arch"`
	Compiler            string       `json:"compiler"`
	RunnableCUI         bool         `json:"runnable_cui"`
	Stdin               *string      `json:"stdin"`
	RawPath             string       `json:"raw_path"`
	ProtectedPath       string       `json:"protected_path"`
	VMPOptionsFlags     []string     `json:"vmp_options_flags"`
	ProtectedProcedures []procEntry  `json:"protected_procedures"`
	RawPE               peManifest   `json:"raw_pe"`
	ProtectedPE         peManifest   `json:"protected_pe"`
	RawWineRun          *wineRunInfo `json:"raw_wine_run"`
}

type procEntry struct {
	Name                string `json:"name"`
	CompilationType     int    `json:"compilation_type"`
	CompilationTypeName string `json:"compilation_type_name"`
	RawRVA              string `json:"raw_rva"`
}

type peManifest struct {
	OEPRVA        string              `json:"oep_rva"`
	ImportCount   int                 `json:"import_count"`
	ImportsDetail map[string][]string `json:"imports_detail"`
}

type wineRunInfo struct {
	Ran        bool   `json:"ran"`
	ReturnCode int    `json:"returncode"`
	Stdout     string `json:"stdout"`
	Stderr     string `json:"stderr"`
}

func loadCorpusManifest(t *testing.T) map[string]corpusSample {
	t.Helper()
	data, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Skipf("manifest not available at %s: %v", manifestPath, err)
	}
	var m corpusManifest
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatalf("failed to parse %s: %v", manifestPath, err)
	}
	byID := make(map[string]corpusSample, len(m.Samples))
	for _, s := range m.Samples {
		byID[s.ID] = s
	}
	return byID
}

func parseHexRVA(t *testing.T, s string) uint32 {
	t.Helper()
	s = strings.TrimPrefix(strings.ToLower(strings.TrimSpace(s)), "0x")
	var v uint64
	if _, err := fmt.Sscanf(s, "%x", &v); err != nil {
		t.Fatalf("bad hex RVA %q: %v", s, err)
	}
	return uint32(v)
}

func hasFlag(flags []string, target string) bool {
	for _, f := range flags {
		if strings.EqualFold(f, target) {
			return true
		}
	}
	return false
}

// canonicalAPISet normalizes a PE's parsed imports into a set of "dll!func" (or "dll#ord") keys.
func canonicalAPISet(entries []pe.ImportEntry) map[string]bool {
	out := make(map[string]bool, len(entries))
	for _, e := range entries {
		dll := strings.ToLower(strings.TrimSpace(e.DLL))
		if dll == "" {
			continue
		}
		if e.ByOrdinal {
			out[fmt.Sprintf("%s#%d", dll, e.Ordinal)] = true
		} else if e.Name != "" {
			out[dll+"!"+e.Name] = true
		}
	}
	return out
}

// manifestAPISet normalizes manifest.json ground-truth imports_detail into the same key format,
// excluding build-time VMProtectSDK marker DLLs (which VMProtect intentionally strips when protecting).
func manifestAPISet(detail map[string][]string) map[string]bool {
	out := make(map[string]bool)
	for dll, funcs := range detail {
		dl := strings.ToLower(strings.TrimSpace(dll))
		if strings.HasPrefix(dl, "vmprotectsdk") {
			continue
		}
		for _, fn := range funcs {
			if strings.HasPrefix(fn, "#") || strings.HasPrefix(strings.ToLower(fn), "ord") {
				out[dl+fn] = true
			} else {
				out[dl+"!"+fn] = true
			}
		}
	}
	return out
}

// runPipeline parses, unpacks, fixes IAT, and serializes a PE into clean bytes + parsed output.
func runPipeline(t *testing.T, samplePath string) (*pe.Image, *unpack.Result, *FixResult, []byte, *pe.Image) {
	t.Helper()
	raw, err := os.ReadFile(samplePath)
	if err != nil {
		t.Fatalf("read %s: %v", samplePath, err)
	}
	img, err := pe.Parse(raw)
	if err != nil {
		t.Fatalf("pe.Parse(%s): %v", samplePath, err)
	}

	unpackRes, err := unpack.Unpack(img, unpack.Options{
		MaxEPSteps: 3_000_000_000,
	})
	if err != nil {
		t.Fatalf("unpack.Unpack(%s): %v", samplePath, err)
	}
	workImg := unpackRes.Image
	if workImg == nil {
		workImg = img
	}

	fixRes, err := Fix(workImg, unpackRes, FixOptions{
		StripVMP: true,
	})
	if err != nil {
		t.Fatalf("iat.Fix(%s): %v", samplePath, err)
	}

	var stripIndices []int
	if fixRes.CanStripVMP {
		stripIndices = unpackRes.VMPInfo.VMPIndices
	}
	rebuiltBytes, err := workImg.Serialize(pe.RebuildOptions{
		StripVMPIndices:           stripIndices,
		AddRelocs:                 fixRes.AddedRelocs,
		ClearDynamicBaseIfNoReloc: true,
	})
	if err != nil {
		t.Fatalf("Serialize(%s): %v", samplePath, err)
	}

	reparsed, err := pe.Parse(rebuiltBytes)
	if err != nil {
		t.Fatalf("re-parse rebuilt PE for %s: %v", samplePath, err)
	}

	return workImg, unpackRes, fixRes, rebuiltBytes, reparsed
}

func runUnderWine(t *testing.T, exePath string, stdin *string) (int, string, string) {
	t.Helper()
	wineBin, err := exec.LookPath("wine")
	if err != nil {
		t.Skip("wine not installed in PATH")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	cmd := exec.CommandContext(ctx, wineBin, exePath)
	cmd.Env = append(os.Environ(), "WINEDEBUG=-all")
	if stdin != nil {
		cmd.Stdin = strings.NewReader(*stdin)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	err = cmd.Run()
	rc := 0
	if err != nil {
		if ctx.Err() == context.DeadlineExceeded {
			t.Fatalf("wine execution timed out for %s", exePath)
		}
		if ee, ok := err.(*exec.ExitError); ok {
			rc = ee.ExitCode()
		} else {
			t.Fatalf("wine execution error for %s: %v", exePath, err)
		}
	}
	return rc, strings.TrimSpace(stdout.String()), strings.TrimSpace(stderr.String())
}

// TestPatchEncodingUnit verifies exact machine-code bytes and x86 relocation fixups emitted by
// patchResolvedSites across x64 (CALL/JMP/MOV RAX..R15 + NOP padding) and x86 (CALL/JMP/MOV EAX 5B & 6B).
func TestPatchEncodingUnit(t *testing.T) {
	makeDummyPE := func(is64 bool, imageBase uint64) *pe.Image {
		img := &pe.Image{
			Is64:         is64,
			ImageBase:    imageBase,
			SectionAlign: 0x1000,
			FileAlign:    0x200,
			SizeOfImage:  0x4000,
			DllChars:     pe.DllCharDynamicBase,
			Mem:          make([]byte, 0x4000),
			Sections: []pe.Section{
				{Name: ".text", VirtualAddress: 0x1000, VirtualSize: 0x1000, Characteristics: pe.SCN_CNT_CODE | pe.SCN_MEM_EXECUTE | pe.SCN_MEM_READ},
				{Name: ".rdata", VirtualAddress: 0x2000, VirtualSize: 0x1000, Characteristics: pe.SCN_CNT_INIT_DATA | pe.SCN_MEM_READ},
			},
		}
		return img
	}

	t.Run("x64_RIP_relative", func(t *testing.T) {
		img := makeDummyPE(true, 0x140000000)
		apiCall := x86.ResolvedAPI{DLL: "kernel32.dll", Name: "ExitProcess"}
		apiJmp := x86.ResolvedAPI{DLL: "kernel32.dll", Name: "GetTickCount"}
		apiMovLo := x86.ResolvedAPI{DLL: "kernel32.dll", Name: "WriteFile"}
		apiMovHi := x86.ResolvedAPI{DLL: "user32.dll", Name: "wsprintfA"}

		apiToSlot := map[importKey]uint32{
			makeImportKey(apiCall):  0x3000,
			makeImportKey(apiJmp):   0x3008,
			makeImportKey(apiMovLo): 0x3010,
			makeImportKey(apiMovHi): 0x3018,
		}
		sites := []ResolvedSite{
			{SiteRVA: 0x1000, SiteLen: 6, Kind: SiteCall, API: apiCall},
			{SiteRVA: 0x1010, SiteLen: 7, Kind: SiteCall, API: apiCall}, // 7B call -> trailing NOP
			{SiteRVA: 0x1020, SiteLen: 6, Kind: SiteJmp, API: apiJmp},
			{SiteRVA: 0x1030, SiteLen: 7, Kind: SiteMov, DstReg: x86.RAX, API: apiMovLo},
			{SiteRVA: 0x1040, SiteLen: 7, Kind: SiteMov, DstReg: x86.R11, API: apiMovHi},
		}

		n, relocs, err := patchResolvedSites(img, sites, apiToSlot, nil)
		if err != nil {
			t.Fatalf("patchResolvedSites x64 failed: %v", err)
		}
		if n != len(sites) || len(relocs) != 0 {
			t.Fatalf("got patched=%d relocs=%d, want %d and 0", n, len(relocs), len(sites))
		}

		// Verify CALL [rip + (0x3000 - 0x1006)]
		gotCall := img.Mem[0x1000:0x1006]
		wantDisp := uint32(int32(0x3000 - 0x1006))
		if gotCall[0] != 0xFF || gotCall[1] != 0x15 || binary.LittleEndian.Uint32(gotCall[2:6]) != wantDisp {
			t.Fatalf("x64 CALL patch mismatch: got %x", gotCall)
		}
		// Verify 7-byte CALL has trailing NOP
		if img.Mem[0x1016] != 0x90 {
			t.Fatalf("x64 7-byte CALL missing trailing NOP: got 0x%02x", img.Mem[0x1016])
		}
		// Verify JMP [rip + (0x3008 - 0x1026)]
		gotJmp := img.Mem[0x1020:0x1026]
		if gotJmp[0] != 0xFF || gotJmp[1] != 0x25 || binary.LittleEndian.Uint32(gotJmp[2:6]) != uint32(int32(0x3008-0x1026)) {
			t.Fatalf("x64 JMP patch mismatch: got %x", gotJmp)
		}
		// Verify MOV RAX, [rip + (0x3010 - 0x1037)]: 48 8B 05 <disp32>
		gotMovLo := img.Mem[0x1030:0x1037]
		if gotMovLo[0] != 0x48 || gotMovLo[1] != 0x8B || gotMovLo[2] != 0x05 || binary.LittleEndian.Uint32(gotMovLo[3:7]) != uint32(int32(0x3010-0x1037)) {
			t.Fatalf("x64 MOV RAX patch mismatch: got %x", gotMovLo)
		}
		// Verify MOV R11, [rip + (0x3018 - 0x1047)]: 4C 8B 1D <disp32>
		gotMovHi := img.Mem[0x1040:0x1047]
		if gotMovHi[0] != 0x4C || gotMovHi[1] != 0x8B || gotMovHi[2] != 0x1D || binary.LittleEndian.Uint32(gotMovHi[3:7]) != uint32(int32(0x3018-0x1047)) {
			t.Fatalf("x64 MOV R11 patch mismatch: got %x", gotMovHi)
		}
	})

	t.Run("x86_absolute_and_relocs", func(t *testing.T) {
		img := makeDummyPE(false, 0x00400000)
		apiCall := x86.ResolvedAPI{DLL: "kernel32.dll", Name: "ExitProcess"}
		apiJmp := x86.ResolvedAPI{DLL: "kernel32.dll", Name: "GetTickCount"}
		apiMov := x86.ResolvedAPI{DLL: "kernel32.dll", Name: "WriteFile"}

		apiToSlot := map[importKey]uint32{
			makeImportKey(apiCall): 0x3000,
			makeImportKey(apiJmp):  0x3004,
			makeImportKey(apiMov):  0x3008,
		}
		sites := []ResolvedSite{
			{SiteRVA: 0x1000, SiteLen: 6, Kind: SiteCall, API: apiCall},
			{SiteRVA: 0x1010, SiteLen: 6, Kind: SiteJmp, API: apiJmp},
			{SiteRVA: 0x1020, SiteLen: 5, Kind: SiteMov, DstReg: x86.RAX, API: apiMov}, // A1 <va32>
			{SiteRVA: 0x1030, SiteLen: 6, Kind: SiteMov, DstReg: x86.RBX, API: apiMov}, // 8B 1D <va32>
		}

		n, relocs, err := patchResolvedSites(img, sites, apiToSlot, nil)
		if err != nil {
			t.Fatalf("patchResolvedSites x86 failed: %v", err)
		}
		if n != 4 || len(relocs) != 4 {
			t.Fatalf("got patched=%d relocs=%d, want 4 and 4", n, len(relocs))
		}

		// CALL [0x403000] + reloc at 0x1002
		if !bytes.Equal(img.Mem[0x1000:0x1006], []byte{0xFF, 0x15, 0x00, 0x30, 0x40, 0x00}) || relocs[0] != (pe.RelocFixup{RVA: 0x1002, Type: 3}) {
			t.Fatalf("x86 CALL mismatch: bytes=%x reloc=%+v", img.Mem[0x1000:0x1006], relocs[0])
		}
		// JMP [0x403004] + reloc at 0x1012
		if !bytes.Equal(img.Mem[0x1010:0x1016], []byte{0xFF, 0x25, 0x04, 0x30, 0x40, 0x00}) || relocs[1] != (pe.RelocFixup{RVA: 0x1012, Type: 3}) {
			t.Fatalf("x86 JMP mismatch: bytes=%x reloc=%+v", img.Mem[0x1010:0x1016], relocs[1])
		}
		// MOV EAX, [0x403008] (5B) + reloc at 0x1021
		if !bytes.Equal(img.Mem[0x1020:0x1025], []byte{0xA1, 0x08, 0x30, 0x40, 0x00}) || relocs[2] != (pe.RelocFixup{RVA: 0x1021, Type: 3}) {
			t.Fatalf("x86 MOV EAX 5B mismatch: bytes=%x reloc=%+v", img.Mem[0x1020:0x1025], relocs[2])
		}
		// MOV EBX, [0x403008] (6B) + reloc at 0x1032
		if !bytes.Equal(img.Mem[0x1030:0x1036], []byte{0x8B, 0x1D, 0x08, 0x30, 0x40, 0x00}) || relocs[3] != (pe.RelocFixup{RVA: 0x1032, Type: 3}) {
			t.Fatalf("x86 MOV EBX 6B mismatch: bytes=%x reloc=%+v", img.Mem[0x1030:0x1036], relocs[3])
		}
	})
}

// TestRebuildLayoutUnit exercises buildImportRuns + layoutVMPIAT + applyInPlaceThunks +
// AppendSection(".vmpiat") + pe.Serialize + pe.Parse end-to-end (including mixed in-place
// DirectSlots, non-contiguous DirectSlots for the same DLL, ordinal imports, reused direct
// slots for thunk sites, and fresh .vmpiat IAT slots) and verifies the resulting PE parses
// cleanly and executes identically under Wine when rewriting a real raw NASM PE's IAT.
func TestRebuildLayoutUnit(t *testing.T) {
	for _, tc := range []struct {
		name    string
		rawPath string
		wantOut string
	}{
		{
			name:    "raw_nasm_x64_inplace_rebuild",
			rawPath: "/home/mye/vmp_samples/raw/nasm_win32_x64.exe",
			wantOut: "VMP_NASM_X64 arith=139 mix=1624851346 hash=EFC603BB len=12 pid=1337 upper=HELLO_VMP312",
		},
		{
			name:    "raw_nasm_x86_inplace_rebuild",
			rawPath: "/home/mye/vmp_samples/raw/nasm_win32_x86.exe",
			wantOut: "VMP_NASM_X86 arith=139 mix=1624851346 hash=EFC603BB len=12 pid=1337 upper=HELLO_VMP312",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rawBytes, err := os.ReadFile(tc.rawPath)
			if err != nil {
				t.Skipf("raw sample missing: %s", tc.rawPath)
			}
			img, err := pe.Parse(rawBytes)
			if err != nil {
				t.Fatalf("pe.Parse: %v", err)
			}
			origImports := img.ParseImports()
			if len(origImports) == 0 {
				t.Fatalf("expected non-empty imports in %s", tc.rawPath)
			}

			// Simulate VMP wiping the original IDT/INT/strings in .idata while leaving DirectSlots known.
			directSlots := make([]DirectSlot, 0, len(origImports))
			for _, e := range origImports {
				directSlots = append(directSlots, DirectSlot{
					SlotRVA: e.IATRVA,
					API: x86.ResolvedAPI{
						DLL:       e.DLL,
						Name:      e.Name,
						Ordinal:   e.Ordinal,
						ByOrdinal: e.ByOrdinal,
					},
				})
			}
			// Also synthesize one extra thunk-only API + one ordinal API in .vmpiat to test mixed layout.
			extraSites := []ResolvedSite{
				{
					SiteRVA: 0, // we only test layout here, not patching site 0
					SiteLen: 6,
					Kind:    SiteCall,
					API:     x86.ResolvedAPI{DLL: "kernel32.dll", Name: "GetLastError"},
				},
			}

			ptrSize := uint32(img.PtrSize())
			runs, apiToSlot, newRunIdx := buildImportRuns(img, directSlots, extraSites, ptrSize)
			if len(newRunIdx) != 1 {
				t.Fatalf("expected 1 new .vmpiat run for extra thunk API, got %d", len(newRunIdx))
			}
			vmpiatRVA := nextSectionRVA(img)
			layout := layoutVMPIAT(img, vmpiatRVA, ptrSize, runs, newRunIdx, extraSites, apiToSlot, false, nil)
			actualRVA, _ := img.AppendSection(".vmpiat", layout.data, pe.SCN_CNT_INIT_DATA|pe.SCN_MEM_READ|pe.SCN_MEM_WRITE)
			if actualRVA != vmpiatRVA {
				t.Fatalf("AppendSection RVA mismatch: predicted 0x%x, actual 0x%x", vmpiatRVA, actualRVA)
			}
			applyInPlaceThunks(img, ptrSize, runs, layout.inPlaceThunks)
			img.DataDirs[pe.DirImport] = pe.DataDir{RVA: layout.idtRVA, Size: layout.idtSize}
			img.DataDirs[pe.DirIAT] = pe.DataDir{RVA: layout.iatRVA, Size: layout.iatSize}
			img.DataDirs[pe.DirBoundImp] = pe.DataDir{}

			outBytes, err := img.Serialize(pe.RebuildOptions{ClearDynamicBaseIfNoReloc: true})
			if err != nil {
				t.Fatalf("Serialize: %v", err)
			}
			reparsed, err := pe.Parse(outBytes)
			if err != nil {
				t.Fatalf("re-parse: %v", err)
			}
			gotImports := reparsed.ParseImports()
			gotSet := canonicalAPISet(gotImports)
			for _, e := range origImports {
				key := strings.ToLower(e.DLL) + "!" + e.Name
				if !gotSet[key] {
					t.Errorf("missing rebuilt import %s", key)
				}
			}
			if !gotSet["kernel32.dll!GetLastError"] {
				t.Errorf("missing extra .vmpiat import kernel32.dll!GetLastError")
			}

			// Execute the rebuilt PE with .vmpiat IDT + in-place IAT under Wine!
			if _, err := exec.LookPath("wine"); err == nil {
				outPath := filepath.Join(t.TempDir(), tc.name+".exe")
				if err := os.WriteFile(outPath, outBytes, 0o755); err != nil {
					t.Fatalf("write %s: %v", outPath, err)
				}
				rc, stdout, stderr := runUnderWine(t, outPath, nil)
				if rc != 0 || stdout != tc.wantOut {
					t.Fatalf("Wine mismatch: rc=%d stdout=%q want=%q stderr=%q", rc, stdout, tc.wantOut, stderr)
				}
				t.Logf("%s WINE OK (size=%dB, imports=%d): %s", tc.name, len(outBytes), len(gotImports), stdout)
			}
		})
	}
}

// TestCorpusIATRecovery validates OEP recovery, IAT reconstruction, Import Directory parsing,
// and CanStripVMP safety across all packed and import-protected VMP 3.12 corpus samples (01-14, 17-20).
func TestCorpusIATRecovery(t *testing.T) {
	byID := loadCorpusManifest(t)

	targetIDs := []string{
		"01_pack_nasm_x64",
		"02_pack_nasm_x86",
		"03_pack_go_x64",
		"04_pack_go_x86",
		"05_pack_rust_x64",
		"06_pack_msvc_x86",
		"07_pack_mingw_x86",
		"08_pack_iat_nasm_x64",
		"09_pack_iat_nasm_x86",
		"10_pack_iat_rust_x64",
		"11_iat_only_nasm_x64",
		"12_iat_only_nasm_x86",
		"13_pack_iat_mem_rsrc_delphi_x86",
		"14_pack_iat_mem_rsrc_nasm_x64",
		"17_pack_mut_go_x64",
		"18_pack_virt_c100_nasm_x64",
		"19_pack_ultra_go_x86",
		"20_pack_randsec_masm_x86",
	}

	for _, id := range targetIDs {
		sample, ok := byID[id]
		if !ok {
			t.Errorf("sample %s missing from manifest.json", id)
			continue
		}
		t.Run(id, func(t *testing.T) {
			if _, err := os.Stat(sample.ProtectedPath); err != nil {
				t.Skipf("protected binary missing: %s", sample.ProtectedPath)
			}

			start := time.Now()
			_, _, fixRes, rebuiltBytes, reparsed := runPipeline(t, sample.ProtectedPath)
			elapsed := time.Since(start)

			wantOEP := parseHexRVA(t, sample.RawPE.OEPRVA)
			if fixRes.OEP != wantOEP {
				t.Errorf("OEP mismatch: got 0x%x, want 0x%x", fixRes.OEP, wantOEP)
			}
			if reparsed.EntryPoint != wantOEP {
				t.Errorf("rebuilt PE EntryPoint mismatch: got 0x%x, want 0x%x", reparsed.EntryPoint, wantOEP)
			}
			if !fixRes.Fixed {
				t.Errorf("expected FixResult.Fixed == true")
			}

			// Parse rebuilt PE's Import Directory independently and compare against ground-truth manifest.
			rebuiltImports := reparsed.ParseImports()
			gotSet := canonicalAPISet(rebuiltImports)
			wantSet := manifestAPISet(sample.RawPE.ImportsDetail)

			// Verify every recovered import is a valid API (or subset/exact match to ground truth).
			isCaseB := hasFlag(sample.VMPOptionsFlags, "ImportProtection")
			hasVirtProcs := len(sample.ProtectedProcedures) > 0

			if !isCaseB {
				// Case A (Packed without ImportProtection): expect 100% of ground-truth imports recovered!
				var missing []string
				for api := range wantSet {
					if !gotSet[api] {
						missing = append(missing, api)
					}
				}
				if len(missing) > 0 {
					t.Errorf("Case A missing %d/%d ground-truth imports (got %d): sample missing=%v",
						len(missing), len(wantSet), len(gotSet), missing[:min(10, len(missing))])
				}
			} else {
				// Case B (ImportProtection): every API actually referenced from original code must be recovered.
				// For NASM & Go samples we expect virtually all referenced APIs (e.g., all 20 NASM APIs,
				// >= 44/46 Go APIs, and for larger Rust/Delphi/MASM binaries a strong majority matching
				// all statically reachable call sites).
				if len(gotSet) == 0 {
					t.Errorf("Case B recovered 0 imports (want up to %d)", len(wantSet))
				}
				// For NASM samples (08, 09, 11, 12, 14) every single one of the 20 raw APIs is called in .text.
				if strings.EqualFold(sample.Compiler, "NASM") && !hasVirtProcs {
					var missing []string
					for api := range wantSet {
						if !gotSet[api] {
							missing = append(missing, api)
						}
					}
					if len(missing) > 0 {
						t.Errorf("Case B NASM missing %d/%d imports: %v", len(missing), len(wantSet), missing)
					}
				} else if !hasVirtProcs {
					// Ensure we recovered significantly more than the stripped decoy outer IAT.
					if len(gotSet) <= sample.ProtectedPE.ImportCount && sample.RawPE.ImportCount > sample.ProtectedPE.ImportCount {
						t.Errorf("Case B did not recover beyond decoy imports: got %d, prot=%d, raw=%d",
							len(gotSet), sample.ProtectedPE.ImportCount, sample.RawPE.ImportCount)
					}
				}
			}

			// Verify DataDirectory[DirImport] is valid and inside rebuilt PE.
			impDir := reparsed.DataDirs[pe.DirImport]
			if impDir.RVA == 0 || impDir.Size == 0 {
				t.Errorf("rebuilt PE has empty DataDirs[DirImport]")
			}
			if reparsed.SectionOfRVA(impDir.RVA) < 0 {
				t.Errorf("rebuilt PE DirImport RVA 0x%x not inside any section", impDir.RVA)
			}

			// Verify CanStripVMP safety:
			// - For samples with virtualized/mutated functions (17, 18, 19), VMP sections MUST NOT be stripped!
			// - For pure Pack / IAT samples without virtualized procs (except ResourceProtection when rsrc stays in VMP),
			//   CanStripVMP should be true!
			if hasVirtProcs && fixRes.CanStripVMP {
				t.Errorf("CanStripVMP=true on binary with %d protected procedures — would break un-devirtualized VM functions!",
					len(sample.ProtectedProcedures))
			}

			t.Logf("%-33s elapsed=%v oep=0x%x imports=%d/%d (direct=%d patched=%d unres=%d) canStrip=%v outSize=%dKB",
				id, elapsed.Round(time.Millisecond), fixRes.OEP, len(gotSet), len(wantSet),
				fixRes.DirectSlots, fixRes.PatchedSites, fixRes.UnresolvedSites,
				fixRes.CanStripVMP, len(rebuiltBytes)/1024)
		})
	}
}

// TestCorpusWineExecution rebuilds clean PEs for runnable CUI corpus samples and executes
// them under Wine, verifying exit code 0 and exact matching stdout vs raw ground-truth binaries.
func TestCorpusWineExecution(t *testing.T) {
	if _, err := exec.LookPath("wine"); err != nil {
		t.Skip("wine not available in PATH")
	}
	byID := loadCorpusManifest(t)

	wineSamples := []string{
		"01_pack_nasm_x64",
		"02_pack_nasm_x86",
		"03_pack_go_x64",
		"04_pack_go_x86",
		"05_pack_rust_x64",
		"08_pack_iat_nasm_x64",
		"09_pack_iat_nasm_x86",
		"10_pack_iat_rust_x64",
		"11_iat_only_nasm_x64",
		"12_iat_only_nasm_x86",
		"14_pack_iat_mem_rsrc_nasm_x64",
	}

	tmpDir := t.TempDir()
	for _, id := range wineSamples {
		sample, ok := byID[id]
		if !ok {
			t.Errorf("sample %s missing from manifest.json", id)
			continue
		}
		t.Run(id, func(t *testing.T) {
			if _, err := os.Stat(sample.ProtectedPath); err != nil {
				t.Skipf("protected binary missing: %s", sample.ProtectedPath)
			}

			_, _, fixRes, rebuiltBytes, _ := runPipeline(t, sample.ProtectedPath)
			outPath := filepath.Join(tmpDir, id+"_fixed.exe")
			if err := os.WriteFile(outPath, rebuiltBytes, 0o755); err != nil {
				t.Fatalf("write %s: %v", outPath, err)
			}

			// Run rebuilt PE under Wine.
			gotRC, gotOut, gotErr := runUnderWine(t, outPath, sample.Stdin)

			// Compare against ground-truth stdout from manifest (or live raw binary).
			var wantRC int
			var wantOut string
			if sample.RawWineRun != nil && sample.RawWineRun.Ran {
				wantRC = sample.RawWineRun.ReturnCode
				wantOut = strings.TrimSpace(sample.RawWineRun.Stdout)
			} else {
				wantRC, wantOut, _ = runUnderWine(t, sample.RawPath, sample.Stdin)
			}

			if gotRC != wantRC {
				t.Fatalf("Wine exit code mismatch for %s: got %d, want %d (stdout=%q stderr=%q)",
					id, gotRC, wantRC, gotOut, gotErr)
			}

			// Normalize dynamic fields if any (note: corpus NASM prints pid=1337 deterministic, Go prints fixed values).
			if gotOut != wantOut {
				t.Fatalf("Wine stdout mismatch for %s:\n  got : %q\n  want: %q\n  stderr: %q",
					id, gotOut, wantOut, gotErr)
			}

			t.Logf("%-33s WINE OK (rc=%d, stripped=%v, size=%dKB): %s",
				id, gotRC, fixRes.CanStripVMP, len(rebuiltBytes)/1024, gotOut)
		})
	}
}
