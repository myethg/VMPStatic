package main

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/notsnakesilent/VMPStatic/devirt"
	"github.com/notsnakesilent/VMPStatic/iat"
	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/unpack"
)

type cliConfig struct {
	inputPath   string
	outputPath  string
	noIAT       bool
	doDevirt    bool
	devirtDump  string
	devirtAsm   bool
	devirtFuncs []uint32
	keepVMP     bool
	stripVMP    bool
	workers     int
	verbose     bool
	showHelp    bool
}

func printUsage() {
	fmt.Fprintf(os.Stderr, `VMPStatic — Pure-Go Static VMProtect Unpacker, IAT Rebuilder & Auto-Devirtualizer

Usage:
  vmpstatic [flags] <input.exe> [output.exe]
  vmpstatic <input.exe> [output.exe] [flags]

Flags:
  --no-iat                   Skip automatic IAT & OEP repair (enabled by default)
  --devirt                   Enable static auto-devirtualization & de-mutation (emits .devirt + patches verified funcs)
  --devirt-dump <path>       Write lifted VMIL & simplified pseudo-assembly report ('-' for stdout)
  --devirt-asm               Print recompiled native disassembly for devirtualized functions
  --devirt-funcs <rvas>      Comma-separated hex function RVAs to target (e.g. 0x1000,0x1030)
  --keep-vmp                 Retain VMP sections in the output PE
  --strip-vmp                Force-strip VMP sections from the output PE
  --workers <N>              Parallel worker goroutines (default: %d)
  -v, --verbose              Verbose pipeline diagnostics & timings
  -h, --help                 Show this help message
`, runtime.NumCPU())
}

func parseCLI(args []string) (*cliConfig, error) {
	cfg := &cliConfig{
		workers: runtime.NumCPU(),
	}
	var positional []string

	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch {
		case arg == "-h" || arg == "--help":
			cfg.showHelp = true
			return cfg, nil
		case arg == "--no-iat":
			cfg.noIAT = true
		case arg == "--devirt":
			cfg.doDevirt = true
		case arg == "--devirt-asm":
			cfg.devirtAsm = true
		case arg == "--keep-vmp":
			cfg.keepVMP = true
		case arg == "--strip-vmp":
			cfg.stripVMP = true
		case arg == "-v" || arg == "--verbose":
			cfg.verbose = true
		case arg == "--devirt-dump":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("--devirt-dump requires a file path (or '-' for stdout)")
			}
			i++
			cfg.devirtDump = args[i]
		case strings.HasPrefix(arg, "--devirt-dump="):
			cfg.devirtDump = strings.TrimPrefix(arg, "--devirt-dump=")
		case arg == "--devirt-funcs":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("--devirt-funcs requires comma-separated hex RVAs")
			}
			i++
			rvas, err := parseHexRVAs(args[i])
			if err != nil {
				return nil, err
			}
			cfg.devirtFuncs = append(cfg.devirtFuncs, rvas...)
		case strings.HasPrefix(arg, "--devirt-funcs="):
			rvas, err := parseHexRVAs(strings.TrimPrefix(arg, "--devirt-funcs="))
			if err != nil {
				return nil, err
			}
			cfg.devirtFuncs = append(cfg.devirtFuncs, rvas...)
		case arg == "--workers":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("--workers requires an integer count")
			}
			i++
			n, err := strconv.Atoi(args[i])
			if err != nil || n < 1 {
				return nil, fmt.Errorf("invalid --workers value %q", args[i])
			}
			cfg.workers = n
		case strings.HasPrefix(arg, "--workers="):
			n, err := strconv.Atoi(strings.TrimPrefix(arg, "--workers="))
			if err != nil || n < 1 {
				return nil, fmt.Errorf("invalid --workers value")
			}
			cfg.workers = n
		case strings.HasPrefix(arg, "-") && arg != "-":
			return nil, fmt.Errorf("unknown flag %q", arg)
		default:
			positional = append(positional, arg)
		}
	}

	if cfg.keepVMP && cfg.stripVMP {
		return nil, fmt.Errorf("--keep-vmp and --strip-vmp cannot both be specified")
	}
	if len(positional) < 1 || len(positional) > 2 {
		return nil, fmt.Errorf("expected <input.exe> [output.exe], got %d positional argument(s)", len(positional))
	}
	cfg.inputPath = positional[0]
	if len(positional) == 2 {
		cfg.outputPath = positional[1]
	} else {
		cfg.outputPath = defaultOutputPath(cfg.inputPath)
	}
	return cfg, nil
}

func defaultOutputPath(in string) string {
	lower := strings.ToLower(in)
	for _, ext := range []string{".exe", ".dll", ".sys"} {
		if strings.HasSuffix(lower, ext) {
			return in[:len(in)-len(ext)] + "_unpacked" + in[len(in)-len(ext):]
		}
	}
	return in + "_unpacked"
}

func parseHexRVAs(s string) ([]uint32, error) {
	var out []uint32
	for _, part := range strings.Split(s, ",") {
		p := strings.TrimSpace(part)
		if p == "" {
			continue
		}
		p = strings.TrimPrefix(strings.TrimPrefix(p, "0x"), "0X")
		v, err := strconv.ParseUint(p, 16, 32)
		if err != nil {
			return nil, fmt.Errorf("invalid hex RVA %q: %w", part, err)
		}
		out = append(out, uint32(v))
	}
	return out, nil
}

func main() {
	cfg, err := parseCLI(os.Args[1:])
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n\n", err)
		printUsage()
		os.Exit(2)
	}
	if cfg.showHelp {
		printUsage()
		return
	}

	tStart := time.Now()
	raw, err := os.ReadFile(cfg.inputPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error reading %q: %v\n", cfg.inputPath, err)
		os.Exit(1)
	}

	// Stage 1: Parse PE & classify VMP sections
	img, err := pe.Parse(raw)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error parsing PE %q: %v\n", cfg.inputPath, err)
		os.Exit(1)
	}
	vmpInfo := img.ClassifyVMP()

	arch := "x86 (PE32)"
	if img.Is64 {
		arch = "x64 (PE32+)"
	}
	fmt.Printf("Target: %s [%s, ImageBase=0x%X, EP=0x%X, Sections=%d]\n",
		cfg.inputPath, arch, img.ImageBase, img.EntryPoint, len(img.Sections))
	if len(vmpInfo.VMPIndices) > 0 {
		var names []string
		for _, idx := range vmpInfo.VMPIndices {
			names = append(names, img.Sections[idx].Name)
		}
		fmt.Printf("VMP Sections: %s (packer=%v, importProt=%v, hint=%s)\n",
			strings.Join(names, ", "), vmpInfo.HasPacker, vmpInfo.HasImportProt, vmpInfo.VersionHint)
	} else {
		fmt.Println("VMP Sections: none detected")
	}

	// Stage 2: Unpack (if packed / VMP EP loader present)
	tUnpack := time.Now()
	unpackRes, err := unpack.Unpack(img, unpack.Options{
		Verbose: cfg.verbose,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "Unpack failed: %v\n", err)
		os.Exit(1)
	}
	img = unpackRes.Image
	vmpInfo = unpackRes.VMPInfo
	if unpackRes.WasPacked || unpackRes.Method != "none" {
		fmt.Printf("[Unpack] version=%s method=%s decompSections=%d OEP=0x%X (%v)\n",
			unpackRes.Version, unpackRes.Method, len(unpackRes.DecompSecs), unpackRes.OEP, time.Since(tUnpack).Round(time.Millisecond))
	} else if cfg.verbose {
		fmt.Printf("[Unpack] image not packed (passthrough, EP=0x%X)\n", img.EntryPoint)
	}

	// Stage 3: Auto IAT Fix + OEP Recovery (enabled by default unless --no-iat)
	var iatRes *iat.FixResult
	var addRelocs []pe.RelocFixup
	canStripVMP := false
	if !cfg.noIAT && (len(vmpInfo.VMPIndices) > 0 || vmpInfo.HasImportProt || unpackRes.WasPacked) {
		tIAT := time.Now()
		iatRes, err = iat.Fix(img, unpackRes, iat.FixOptions{
			Workers:  cfg.workers,
			StripVMP: !cfg.keepVMP,
			Verbose:  cfg.verbose,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "IAT fix warning: %v\n", err)
		} else if iatRes != nil {
			addRelocs = append(addRelocs, iatRes.AddedRelocs...)
			canStripVMP = iatRes.CanStripVMP
			if iatRes.Fixed {
				fmt.Printf("[IAT] fixed=true imports=%d (%d DLLs) patchedSites=%d directSlots=%d unresolved=%d OEP=0x%X canStripVMP=%v (%v)\n",
					iatRes.TotalImports, iatRes.DLLCount, iatRes.PatchedSites, iatRes.DirectSlots,
					iatRes.UnresolvedSites, iatRes.OEP, iatRes.CanStripVMP, time.Since(tIAT).Round(time.Millisecond))
			} else if cfg.verbose {
				fmt.Printf("[IAT] no IAT rebuild required (OEP=0x%X, %v)\n",
					iatRes.OEP, time.Since(tIAT).Round(time.Millisecond))
			}
		}
	}

	// Stage 4: Static Auto-Devirtualization & De-Mutation
	wantDevirt := cfg.doDevirt || cfg.devirtDump != "" || cfg.devirtAsm || len(cfg.devirtFuncs) > 0
	var devirtRes *devirt.Result
	if wantDevirt {
		tDevirt := time.Now()
		devirtRes, err = devirt.Run(img, vmpInfo, devirt.Options{
			EnablePatch: cfg.doDevirt,
			FilterRVAs:  cfg.devirtFuncs,
			Workers:     cfg.workers,
			Verbose:     cfg.verbose,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "Devirt failed: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("[Devirt] discovered=%d lifted=%d complete=%d verified=%d patched=%d devirtSecRVA=0x%X (%v)\n",
			devirtRes.Discovered, devirtRes.Lifted, devirtRes.Complete,
			devirtRes.Verified, devirtRes.Patched, devirtRes.DevirtSecRVA,
			time.Since(tDevirt).Round(time.Millisecond))

		// If unpatched virtualized functions remain, do NOT strip VMP sections automatically.
		if devirtRes.Discovered > devirtRes.Patched {
			canStripVMP = false
		}

		if cfg.devirtDump != "" {
			if cfg.devirtDump == "-" {
				fmt.Print(devirtRes.ReportText)
			} else {
				if err := os.WriteFile(cfg.devirtDump, []byte(devirtRes.ReportText), 0644); err != nil {
					fmt.Fprintf(os.Stderr, "Error writing --devirt-dump %q: %v\n", cfg.devirtDump, err)
					os.Exit(1)
				}
				fmt.Printf("[Devirt] IR report written to %q\n", cfg.devirtDump)
			}
		}

		if cfg.devirtAsm {
			for _, cf := range devirtRes.Funcs {
				if cf == nil || cf.IR == nil || len(cf.Code) == 0 {
					continue
				}
				baseVA := img.ImageBase + uint64(cf.DevirtRVA)
				if cf.DevirtRVA == 0 {
					baseVA = img.ImageBase + uint64(cf.IR.EntryRVA)
				}
				fmt.Print(devirt.FormatAsm(cf.IR, cf.Code, baseVA))
			}
		}
	}

	// Stage 5: Serialize clean PE with safe VMP section stripping policy
	var stripIndices []int
	switch {
	case cfg.keepVMP:
		stripIndices = nil
	case cfg.stripVMP:
		stripIndices = append(stripIndices, vmpInfo.VMPIndices...)
	case canStripVMP && len(vmpInfo.VMPIndices) > 0:
		stripIndices = append(stripIndices, vmpInfo.VMPIndices...)
	}

	// Never strip sections if only running dump/analysis on a non-packed, non-IAT-fixed binary
	// unless user explicitly requested --strip-vmp.
	if !cfg.stripVMP && !unpackRes.WasPacked && (iatRes == nil || !iatRes.Fixed) && (devirtRes == nil || devirtRes.Patched == 0) {
		stripIndices = nil
	}

	outBytes, err := img.Serialize(pe.RebuildOptions{
		StripVMPIndices:           stripIndices,
		AddRelocs:                 addRelocs,
		ClearDynamicBaseIfNoReloc: true,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error serializing output PE: %v\n", err)
		os.Exit(1)
	}

	if err := os.WriteFile(cfg.outputPath, outBytes, 0755); err != nil {
		fmt.Fprintf(os.Stderr, "Error writing %q: %v\n", cfg.outputPath, err)
		os.Exit(1)
	}
	fmt.Printf("Done: wrote %q (%d bytes, strippedVMP=%d) in %v\n",
		cfg.outputPath, len(outBytes), len(stripIndices), time.Since(tStart).Round(time.Millisecond))
}
