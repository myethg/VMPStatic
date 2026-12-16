package unpack

import (
	"fmt"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/x86"
)

// Options controls static unpacking behavior.
type Options struct {
	MaxEPSteps uint64 // default 3_000_000_000 (DefaultMaxEPSteps)
	Verbose    bool
	OnProgress func(steps uint64, unpackedSecs int, writtenSlots int)
}

// Result holds the unpacked in-memory PE image, detected VMP metadata, recovered OEP,
// and an optional live x86.WinEnv reused directly by the iat package without re-running EP.
type Result struct {
	Image      *pe.Image // unpacked in-memory PE image (Mem has decompressed sections & EntryPoint = OEP if recovered)
	VMPInfo    pe.VMPSectionInfo
	Version    string      // detected version (e.g. "3.12", "3.9-3.10", "3.x", "2.x")
	WasPacked  bool
	Method     string      // "legacy", "v39", "v312-arx", "v312-ep", "none"
	OEP        uint32      // recovered OEP RVA (0 if not recovered)
	WinEnv     *x86.WinEnv // non-nil if EP loader ran (reused directly by iat package)
	DecompSecs []int       // indices of decompressed sections
}

// Unpack statically detects and unpacks VMProtect 1.x-3.12+ PE images.
//
// Strategy:
//  1. Classify VMP sections via img.ClassifyVMP() and version heuristics via Detect(img).
//  2. If the binary is NOT packed and EP is NOT inside a VMP loader section (e.g. raw
//     unprotected binaries or virt-only binaries like samples 15/16), return a clean
//     passthrough clone with WasPacked=false and Method="none".
//  3. If packed sections exist and ImportProtection is NOT detected, try the fast
//     millisecond-level static PACKER_INFO unpacker first (VMP 2.x-3.8 legacy plaintext
//     table and VMP 3.9-3.10 rol7 table). Note that VMP 3.12 encrypts PACKER_INFO with
//     the 3-round ARX cipher so legacy/v39 cleanly falls through without false hits.
//  4. Otherwise (VMP 3.12+ packed, ImportProtection-only with EP in VMP loader, or
//     packed + ImportProtection), run the VMP 3.12 static EP loader (x86.WinEnv) once
//     to decompress all sections, populate IAT/encrypted slots, recover exact OEP, and
//     retain Result.WinEnv for zero-rework handoff to iat.Fix.
func Unpack(img *pe.Image, opts Options) (*Result, error) {
	if img == nil {
		return nil, fmt.Errorf("unpack: nil PE image")
	}

	vmpInfo := img.ClassifyVMP()
	det := Detect(img)
	dests := packedSections(img)

	epIdx := getEntryPointSection(img)
	epInVMP := isIndexInSlice(epIdx, vmpInfo.VMPIndices) ||
		(vmpInfo.VMPLoaderIdx >= 0 && epIdx == vmpInfo.VMPLoaderIdx)

	hasPackedSecs := len(dests) > 0 || vmpInfo.HasPacker

	// Non-packed binary whose EP is already in original code (e.g. raw PE or virt-only).
	if !hasPackedSecs && !epInVMP && !vmpInfo.HasImportProt {
		ver := det.Version
		if ver == "" && len(vmpInfo.VMPIndices) > 0 {
			ver = vmpInfo.VersionHint
		}
		return &Result{
			Image:     img.Clone(),
			VMPInfo:   vmpInfo,
			Version:   ver,
			WasPacked: false,
			Method:    "none",
			OEP:       img.EntryPoint,
		}, nil
	}

	// Fast static PACKER_INFO path for older VMP 1.x-3.10 packed binaries when
	// ImportProtection is not enabled. (For VMP 3.12, PACKER_INFO is ARX-encrypted
	// and locatePackerInfo returns an error immediately, falling through cleanly.)
	if len(dests) > 0 && !vmpInfo.HasImportProt && !isLikelyVMP312(vmpInfo, det) {
		if loc, err := locatePackerInfo(img, dests); err == nil {
			if opts.Verbose {
				fmt.Printf("[unpack] matched static PACKER_INFO (legacy=%v v39=%v entries=%d)\n",
					loc.legacy, loc.v39, len(loc.entries))
			}
			return unpackLegacyOrV39(img, loc, vmpInfo, det, opts.Verbose)
		}
	}

	// Also attempt legacy/v39 even if VersionHint looked like 3.12+ when there is no
	// ImportProtection, ONLY as a fallback? Wait: checking locatePackerInfo on 3.12 is
	// fast only if we check legacy first; findPackerInfoV39 scans all bytes of img.Raw
	// (~10 MB) which takes ~15-30ms on large 3.12 binaries. Since VMP 3.12 binaries
	// never have plaintext/rol7 PACKER_INFO, skipping findPackerInfoV39 when VMP 3.12+
	// is strongly indicated saves latency, while we still try it if EP emulation fails!
	res, epErr := unpackVMP312(img, vmpInfo, det, opts)
	if epErr == nil {
		// If this was ImportProtection-only (no packed sections, EP ran in VMP loader),
		// ensure WasPacked accurately reflects whether sections were actually packed.
		if !hasPackedSecs && len(res.DecompSecs) == 0 {
			res.WasPacked = false
		}
		return res, nil
	}

	// Fallback: if EP emulation failed on a packed binary and we hadn't tried legacy/v39 yet,
	// give locatePackerInfo one last shot (covers older VMP 2.x-3.10 binaries misclassified as 3.12+).
	if len(dests) > 0 {
		if loc, locErr := locatePackerInfo(img, dests); locErr == nil {
			return unpackLegacyOrV39(img, loc, vmpInfo, det, opts.Verbose)
		}
	}

	return nil, epErr
}

func isLikelyVMP312(vmpInfo pe.VMPSectionInfo, det DetectResult) bool {
	if vmpInfo.VersionHint == "3.12" || vmpInfo.VersionHint == "3.12+" {
		return true
	}
	if det.Version == "3.12" || det.Version == "3.12+" {
		return true
	}
	return false
}

func isIndexInSlice(idx int, s []int) bool {
	if idx < 0 {
		return false
	}
	for _, v := range s {
		if v == idx {
			return true
		}
	}
	return false
}
