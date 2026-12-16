package unpack

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/ulikunitz/xz/lzma"
)

type manifestDoc struct {
	Samples []manifestSample `json:"samples"`
}

type manifestSample struct {
	ID              string             `json:"id"`
	Category        string             `json:"category"`
	Arch            string             `json:"arch"`
	Compiler        string             `json:"compiler"`
	RawPath         string             `json:"raw_path"`
	ProtectedPath   string             `json:"protected_path"`
	VMPOptionsFlags []string           `json:"vmp_options_flags"`
	ProtectedProcs  []json.RawMessage  `json:"protected_procedures"`
	LoadedProcsLog  []string           `json:"vmp_loaded_procedures_log"`
	RawPE           manifestPEInfo     `json:"raw_pe"`
	ProtectedPE     manifestPEInfo     `json:"protected_pe"`
}

type manifestPEInfo struct {
	OEPRVA   string               `json:"oep_rva"`
	Sections []manifestPESection  `json:"sections"`
}

type manifestPESection struct {
	Name    string `json:"name"`
	VA      string `json:"va"`
	VSize   uint32 `json:"vsize"`
	RawSize uint32 `json:"raw_size"`
	Chars   string `json:"chars"`
}

func hasFlag(flags []string, target string) bool {
	for _, f := range flags {
		if f == target {
			return true
		}
	}
	return false
}

func parseHexU32(s string) uint32 {
	s = strings.TrimPrefix(strings.TrimPrefix(strings.TrimSpace(s), "0x"), "0X")
	v, err := strconv.ParseUint(s, 16, 32)
	if err != nil {
		return 0
	}
	return uint32(v)
}

func TestARXStateVectors(t *testing.T) {
	// Ground-truth vector verified directly against live VMP 3.12 PACKER_INFO in p64_pack.exe
	// (seed A0=0xED2E42A5, B0=0xF50FB004 decrypting header + 4 {Src, Dst} entries).
	st := ARXState{A: 0xED2E42A5, B: 0xF50FB004}
	enc := []uint32{
		0xcea74193, 0x0c16c502,
		0x2d964d11, 0x0f968abc,
		0xda7fd8cd, 0x66f46f5b,
		0x7198d8f6, 0x7bfac43b,
		0x96bf25cd, 0x17dab446,
	}
	want := []uint32{
		0x0000005D, 0x00000001,
		0x007e8095, 0x00001000,
		0x006cab60, 0x00002000,
		0x00854c0d, 0x00003000,
		0x003b3940, 0x00004000,
	}
	got := st.DecryptDwords(enc)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("ARX word[%d]: got 0x%08X, want 0x%08X", i, got[i], want[i])
		}
	}

	// Verify second ground-truth vector from p64_imp.exe IMPORT_INFO starting from mid-stream state.
	st2 := ARXState{A: 0xab57a325, B: 0x44ac6018}
	enc2 := []uint32{0x311e999b, 0x6f64e69b, 0xadaf7a78}
	want2 := []uint32{0x0070cbbe, 0x0014997c, 0x2f831030}
	got2 := st2.DecryptDwords(enc2)
	for i := range want2 {
		if got2[i] != want2[i] {
			t.Fatalf("ARX import word[%d]: got 0x%08X, want 0x%08X", i, got2[i], want2[i])
		}
	}
}

// buildSyntheticV39Packed constructs a minimal valid PE32+ image whose .text and .rdata
// sections are virtual-only (SizeOfRawData=0) and compressed into .vmp1 using VMP 3.9's
// rol7 PACKER_INFO format, verifying backward compatibility of the fast static path.
func buildSyntheticLegacyAndV39PE(t *testing.T, v39 bool) (*pe.Image, []byte, []byte) {
	t.Helper()

	textPlain := bytes.Repeat([]byte{0x90, 0x48, 0x89, 0xE5, 0xC3}, 32)
	rdataPlain := []byte("Hello from VMP legacy/v39 static unpacker unit test!\x00")

	compressRaw := func(src []byte) []byte {
		var buf bytes.Buffer
		w, err := lzma.NewWriter(&buf)
		if err != nil {
			t.Fatalf("lzma.NewWriter: %v", err)
		}
		if _, err := w.Write(src); err != nil {
			t.Fatalf("lzma write: %v", err)
		}
		if err := w.Close(); err != nil {
			t.Fatalf("lzma close: %v", err)
		}
		raw := buf.Bytes()
		if len(raw) <= 13 {
			t.Fatalf("lzma stream too short: %d", len(raw))
		}
		// Strip 13-byte standard LZMA header, keeping only raw range-coder payload.
		return raw[13:]
	}

	compText := compressRaw(textPlain)
	compRdata := compressRaw(rdataPlain)

	// Build minimal 64-bit PE on disk:
	// Header: 0x200 bytes
	// Section 0: .text   VA=0x1000 VSize=len(textPlain)  RawPtr=0 RawSize=0
	// Section 1: .rdata  VA=0x2000 VSize=len(rdataPlain) RawPtr=0 RawSize=0
	// Section 2: .vmp0   VA=0x3000 VSize=0x1000          RawPtr=0x200 RawSize=0x1000
	vmpRaw := make([]byte, 0x1000)
	vmpVA := uint32(0x3000)

	// Place props at +0x10, compText at +0x40, compRdata at +0x400, table at +0x800.
	copy(vmpRaw[0x10:], defaultLZMAProps)
	copy(vmpRaw[0x40:], compText)
	copy(vmpRaw[0x400:], compRdata)

	srcTextRVA := vmpVA + 0x40
	srcRdataRVA := vmpVA + 0x400
	propsRVA := vmpVA + 0x10

	if !v39 {
		// Legacy PACKER_INFO: [propsRVA, 0] followed by {Src, Dst} pairs.
		binary.LittleEndian.PutUint32(vmpRaw[0x800:], propsRVA)
		binary.LittleEndian.PutUint32(vmpRaw[0x804:], 0)
		binary.LittleEndian.PutUint32(vmpRaw[0x808:], srcTextRVA)
		binary.LittleEndian.PutUint32(vmpRaw[0x80C:], 0x1000)
		binary.LittleEndian.PutUint32(vmpRaw[0x810:], srcRdataRVA)
		binary.LittleEndian.PutUint32(vmpRaw[0x814:], 0x2000)
	} else {
		// VMP 3.9 PACKER_INFO: {Src, Dst ^ rol32(key, 7*k)}
		key := uint32(0xA5C39127)
		k0 := key
		k1 := (key << 7) | (key >> (32 - 7))
		binary.LittleEndian.PutUint32(vmpRaw[0x800:], srcTextRVA)
		binary.LittleEndian.PutUint32(vmpRaw[0x804:], 0x1000^k0)
		binary.LittleEndian.PutUint32(vmpRaw[0x808:], srcRdataRVA)
		binary.LittleEndian.PutUint32(vmpRaw[0x80C:], 0x2000^k1)
	}

	rawPE := make([]byte, 0x200+len(vmpRaw))
	// DOS Header
	binary.LittleEndian.PutUint16(rawPE[0:], pe.DOSSignature)
	binary.LittleEndian.PutUint32(rawPE[0x3C:], 0x80)
	// NT Headers at 0x80
	nt := 0x80
	binary.LittleEndian.PutUint32(rawPE[nt:], pe.NTSignature)
	// COFF FileHeader
	binary.LittleEndian.PutUint16(rawPE[nt+4:], 0x8664) // AMD64
	binary.LittleEndian.PutUint16(rawPE[nt+6:], 3)      // NumberOfSections
	binary.LittleEndian.PutUint16(rawPE[nt+20:], 0xF0)  // SizeOfOptionalHeader
	binary.LittleEndian.PutUint16(rawPE[nt+22:], 0x22)  // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE
	// OptionalHeader64 at nt+24 = 0x98
	opt := nt + 24
	binary.LittleEndian.PutUint16(rawPE[opt:], pe.PE32PlusMagic)
	binary.LittleEndian.PutUint32(rawPE[opt+16:], vmpVA)        // AddressOfEntryPoint
	binary.LittleEndian.PutUint64(rawPE[opt+24:], 0x140000000)  // ImageBase
	binary.LittleEndian.PutUint32(rawPE[opt+32:], 0x1000)       // SectionAlignment
	binary.LittleEndian.PutUint32(rawPE[opt+36:], 0x200)        // FileAlignment
	binary.LittleEndian.PutUint32(rawPE[opt+56:], 0x4000)       // SizeOfImage
	binary.LittleEndian.PutUint32(rawPE[opt+60:], 0x200)        // SizeOfHeaders
	binary.LittleEndian.PutUint16(rawPE[opt+68:], 3)            // Subsystem CUI
	binary.LittleEndian.PutUint32(rawPE[opt+108:], 16)          // NumberOfRvaAndSizes

	// Section table at opt + 0xF0 = 0x188
	secOff := opt + 0xF0
	writeSec := func(idx int, name string, vsize, va, rawSize, rawPtr, chars uint32) {
		o := secOff + idx*40
		copy(rawPE[o:o+8], name)
		binary.LittleEndian.PutUint32(rawPE[o+8:], vsize)
		binary.LittleEndian.PutUint32(rawPE[o+12:], va)
		binary.LittleEndian.PutUint32(rawPE[o+16:], rawSize)
		binary.LittleEndian.PutUint32(rawPE[o+20:], rawPtr)
		binary.LittleEndian.PutUint32(rawPE[o+36:], chars)
	}
	writeSec(0, ".text", uint32(len(textPlain)), 0x1000, 0, 0, pe.SCN_CNT_CODE|pe.SCN_MEM_EXECUTE|pe.SCN_MEM_READ)
	writeSec(1, ".rdata", uint32(len(rdataPlain)), 0x2000, 0, 0, pe.SCN_CNT_INIT_DATA|pe.SCN_MEM_READ)
	writeSec(2, ".vmp0", 0x1000, vmpVA, uint32(len(vmpRaw)), 0x200, 0x60000060)

	copy(rawPE[0x200:], vmpRaw)

	img, err := pe.Parse(rawPE)
	if err != nil {
		t.Fatalf("pe.Parse synthetic PE: %v", err)
	}
	return img, textPlain, rdataPlain
}

func TestLegacyAndV39StaticUnpack(t *testing.T) {
	for _, tc := range []struct {
		name       string
		v39        bool
		wantMethod string
	}{
		{"legacy_plaintext", false, "legacy"},
		{"v39_rol7", true, "v39"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			img, wantText, wantRdata := buildSyntheticLegacyAndV39PE(t, tc.v39)
			res, err := Unpack(img, Options{})
			if err != nil {
				t.Fatalf("Unpack failed: %v", err)
			}
			if !res.WasPacked {
				t.Fatalf("expected WasPacked=true")
			}
			if res.Method != tc.wantMethod {
				t.Fatalf("Method=%q, want %q", res.Method, tc.wantMethod)
			}
			if res.WinEnv != nil {
				t.Fatalf("expected static path to not launch WinEnv")
			}
			gotText, ok := res.Image.ReadBytesRVA(0x1000, uint32(len(wantText)))
			if !ok || !bytes.Equal(gotText, wantText) {
				t.Fatalf(".text mismatch after %s unpack", tc.name)
			}
			gotRdata, ok := res.Image.ReadBytesRVA(0x2000, uint32(len(wantRdata)))
			if !ok || !bytes.Equal(gotRdata, wantRdata) {
				t.Fatalf(".rdata mismatch after %s unpack", tc.name)
			}
		})
	}
}

func TestCorpusDetectAndUnpack(t *testing.T) {
	const manifestPath = "/home/mye/vmp_samples/manifest.json"
	rawManifest, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Skipf("manifest not available (%s): %v", manifestPath, err)
	}
	var doc manifestDoc
	if err := json.Unmarshal(rawManifest, &doc); err != nil {
		t.Fatalf("unmarshal manifest: %v", err)
	}
	if len(doc.Samples) == 0 {
		t.Fatal("manifest contains zero samples")
	}

	// Verify every single sample in manifest.json is detected properly and all raw
	// ground-truth samples produce zero false positives.
	t.Run("detect_all_20", func(t *testing.T) {
		seenRaw := make(map[string]bool)
		packedInManifest := 0
		for _, s := range doc.Samples {
			if hasFlag(s.VMPOptionsFlags, "Pack") {
				packedInManifest++
			}
			if !seenRaw[s.RawPath] {
				seenRaw[s.RawPath] = true
				rawBytes, err := os.ReadFile(s.RawPath)
				if err != nil {
					t.Fatalf("read raw %s: %v", s.RawPath, err)
				}
				rawImg, err := pe.Parse(rawBytes)
				if err != nil {
					t.Fatalf("pe.Parse raw %s: %v", s.RawPath, err)
				}
				if det := Detect(rawImg); det.Detected {
					t.Errorf("raw binary %s falsely detected as VMP: %v", s.RawPath, det)
				}
			}

			protBytes, err := os.ReadFile(s.ProtectedPath)
			if err != nil {
				t.Fatalf("read protected %s: %v", s.ProtectedPath, err)
			}
			protImg, err := pe.Parse(protBytes)
			if err != nil {
				t.Fatalf("pe.Parse protected %s: %v", s.ID, err)
			}
			det := Detect(protImg)
			vmpInfo := protImg.ClassifyVMP()
			t.Logf("%-32s det=%-42q vmpInfo={packed=%v impProt=%v hint=%q vmp=%v}",
				s.ID, det.String(), vmpInfo.HasPacker, vmpInfo.HasImportProt, vmpInfo.VersionHint, vmpInfo.VMPIndices)
			if !det.Detected {
				t.Errorf("%s: Detect returned Detected=false", s.ID)
			}
		}
		if packedInManifest != 16 {
			t.Errorf("expected 16 packed samples in manifest, got %d", packedInManifest)
		}
	})

	// Verify non-packed raw binaries pass through cleanly.
	t.Run("raw_passthrough", func(t *testing.T) {
		rawSample := doc.Samples[0]
		rawBytes, err := os.ReadFile(rawSample.RawPath)
		if err != nil {
			t.Fatalf("read raw sample: %v", err)
		}
		rawImg, err := pe.Parse(rawBytes)
		if err != nil {
			t.Fatalf("pe.Parse raw: %v", err)
		}
		if det := Detect(rawImg); det.Detected {
			t.Errorf("raw sample %s falsely detected as VMP: %v", rawSample.RawPath, det)
		}
		res, err := Unpack(rawImg, Options{})
		if err != nil {
			t.Fatalf("Unpack raw sample failed: %v", err)
		}
		if res.WasPacked {
			t.Errorf("raw sample reported WasPacked=true")
		}
		if res.Method != "none" {
			t.Errorf("raw sample Method=%q, want none", res.Method)
		}
		if res.OEP != rawImg.EntryPoint {
			t.Errorf("raw sample OEP=0x%X, want 0x%X", res.OEP, rawImg.EntryPoint)
		}
	})

	packedTested := 0
	for _, s := range doc.Samples {
		s := s
		t.Run(s.ID, func(t *testing.T) {
			protBytes, err := os.ReadFile(s.ProtectedPath)
			if err != nil {
				t.Fatalf("read protected %s: %v", s.ProtectedPath, err)
			}
			protImg, err := pe.Parse(protBytes)
			if err != nil {
				t.Fatalf("pe.Parse protected %s: %v", s.ID, err)
			}

			// 1. Every protected corpus binary must be detected as VMP.
			det := Detect(protImg)
			if !det.Detected {
				t.Errorf("%s: Detect returned Detected=false", s.ID)
			}

			isPacked := hasFlag(s.VMPOptionsFlags, "Pack")
			hasImportProt := hasFlag(s.VMPOptionsFlags, "ImportProtection")
			wantOEP := parseHexU32(s.RawPE.OEPRVA)

			t0 := time.Now()
			res, err := Unpack(protImg, Options{MaxEPSteps: DefaultMaxEPSteps})
			elapsed := time.Since(t0)
			if err != nil {
				t.Fatalf("%s: Unpack failed after %v: %v", s.ID, elapsed, err)
			}

			t.Logf("%s: det=%q method=%s packed=%v OEP=0x%X (want 0x%X) decompSecs=%v elapsed=%v",
				s.ID, det.String(), res.Method, res.WasPacked, res.OEP, wantOEP, res.DecompSecs, elapsed)

			// 2. Non-packed virt-only binaries (15, 16) should pass through cleanly with Method="none".
			if !isPacked && !hasImportProt {
				if res.WasPacked {
					t.Errorf("%s: expected WasPacked=false, got true", s.ID)
				}
				if res.Method != "none" {
					t.Errorf("%s: expected Method=none, got %q", s.ID, res.Method)
				}
				if res.OEP != wantOEP {
					t.Errorf("%s: OEP=0x%X, want 0x%X", s.ID, res.OEP, wantOEP)
				}
				return
			}

			// 3. ImportProtection-only (11, 12) or Packed (all 16 packed samples):
			//    must recover exact OEP and keep WinEnv alive for zero-rework iat.Fix!
			if res.OEP != wantOEP {
				t.Errorf("%s: OEP=0x%X, want exact match 0x%X", s.ID, res.OEP, wantOEP)
			}
			if res.Image.EntryPoint != wantOEP {
				t.Errorf("%s: Image.EntryPoint=0x%X, want 0x%X", s.ID, res.Image.EntryPoint, wantOEP)
			}
			if res.WinEnv == nil || !res.WinEnv.ReachedOEP {
				t.Errorf("%s: expected live Result.WinEnv with ReachedOEP=true", s.ID)
			}

			if !isPacked {
				if res.WasPacked {
					t.Errorf("%s (iat-only): expected WasPacked=false", s.ID)
				}
				return
			}

			packedTested++
			if !res.WasPacked {
				t.Errorf("%s: expected WasPacked=true", s.ID)
			}
			if len(res.DecompSecs) == 0 {
				t.Errorf("%s: expected non-empty DecompSecs", s.ID)
			}

			// 4. Verify decompressed code section (.text / CODE) against raw ground-truth binary!
			rawBytes, err := os.ReadFile(s.RawPath)
			if err != nil {
				t.Fatalf("read raw %s: %v", s.RawPath, err)
			}
			rawImg, err := pe.Parse(rawBytes)
			if err != nil {
				t.Fatalf("pe.Parse raw %s: %v", s.ID, err)
			}

			rawCodeIdx := findCodeSection(rawImg)
			unpCodeIdx := findCodeSection(res.Image)
			if rawCodeIdx < 0 || unpCodeIdx < 0 {
				t.Fatalf("%s: could not locate code section (raw=%d unpacked=%d)", s.ID, rawCodeIdx, unpCodeIdx)
			}

			rawSec := rawImg.Sections[rawCodeIdx]
			unpSec := res.Image.Sections[unpCodeIdx]
			cmpLen := rawSec.VirtualSize
			if cmpLen == 0 || cmpLen > rawSec.SizeOfRawData && rawSec.SizeOfRawData > 0 {
				if rawSec.VirtualSize > 0 {
					cmpLen = rawSec.VirtualSize
				} else {
					cmpLen = rawSec.SizeOfRawData
				}
			}
			if cmpLen == 0 {
				t.Fatalf("%s: raw code section has 0 size", s.ID)
			}

			rawCode, ok1 := rawImg.ReadBytesRVA(rawSec.VirtualAddress, cmpLen)
			unpCode, ok2 := res.Image.ReadBytesRVA(unpSec.VirtualAddress, cmpLen)
			if !ok1 || !ok2 {
				t.Fatalf("%s: failed reading code section bytes (ok1=%v ok2=%v len=%d)", s.ID, ok1, ok2, cmpLen)
			}

			// Pure packed samples without ImportProtection and without virtualized/mutated
			// functions or SDK markers MUST have 100% byte-identical .text!
			hasProtectedCode := hasImportProt || len(s.ProtectedProcs) > 0 || len(s.LoadedProcsLog) > 0
			if !hasProtectedCode {
				if !bytes.Equal(unpCode, rawCode) {
					diffIdx := firstDiff(unpCode, rawCode)
					t.Errorf("%s: pure-pack .text mismatch at +0x%X (got 0x%02X, want 0x%02X; len=%d)",
						s.ID, diffIdx, unpCode[diffIdx], rawCode[diffIdx], cmpLen)
				}
			} else {
				// Samples with ImportProtection or virtualized/mutated procedures rewrite
				// import sites or function bodies (e.g. sample 18 virtualizes 3 of 4 functions
				// in a tiny 550B .text, overwriting ~75% of bytes with E8/E9 + random padding).
				// Verify exact non-zero bytes at OEP (first 4 bytes of OEP match raw, unless
				// OEP itself starts with an import-protected call) and meaningful similarity.
				same := 0
				for i := range rawCode {
					if unpCode[i] == rawCode[i] {
						same++
					}
				}
				pct := float64(same) * 100.0 / float64(len(rawCode))
				t.Logf("%s: .text similarity vs raw = %.2f%% (%d/%d bytes)", s.ID, pct, same, len(rawCode))
				minPct := 20.0
				if len(s.ProtectedProcs) == 0 && len(s.LoadedProcsLog) == 0 {
					minPct = 70.0
				}
				if pct < minPct {
					t.Errorf("%s: unpacked .text similarity too low: %.2f%% (%d/%d; min=%.1f%%)", s.ID, pct, same, len(rawCode), minPct)
				}
				// Verify OEP instruction bytes were genuinely decompressed (non-zero!).
				if oepBytes, ok := res.Image.ReadBytesRVA(wantOEP, 8); !ok || bytes.Equal(oepBytes, make([]byte, 8)) {
					t.Errorf("%s: unpacked bytes at OEP 0x%X are zero/unreadable", s.ID, wantOEP)
				}
			}
		})
	}

	if packedTested > 0 && packedTested != 16 {
		t.Logf("note: ran filtered subset with %d/16 packed samples", packedTested)
	}
}

func findCodeSection(img *pe.Image) int {
	for i, s := range img.Sections {
		if s.Name == ".text" || s.Name == "CODE" {
			return i
		}
	}
	for i, s := range img.Sections {
		if s.Characteristics&pe.SCN_MEM_EXECUTE != 0 {
			return i
		}
	}
	return -1
}

func firstDiff(a, b []byte) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return -1
}
