package main

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/notsnakesilent/VMPStatic/devirt"
	"github.com/notsnakesilent/VMPStatic/iat"
	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/unpack"
)

// ANSI palette for crisp Windows CMD (VT100) & Linux terminal output.
var (
	useColor   = true
	cReset     = "\033[0m"
	cBold      = "\033[1m"
	cDim       = "\033[2m"
	cRed       = "\033[91m"
	cGreen     = "\033[92m"
	cYellow    = "\033[93m"
	cBlue      = "\033[94m"
	cMagenta   = "\033[95m"
	cCyan      = "\033[96m"
	cWhite     = "\033[97m"
	cBgBlue    = "\033[44m"
	cBgMagenta = "\033[45m"
)

func initColors(noColor bool) {
	if noColor || !enableVirtualTerminal() {
		useColor = false
		cReset, cBold, cDim = "", "", ""
		cRed, cGreen, cYellow, cBlue, cMagenta, cCyan, cWhite = "", "", "", "", "", "", ""
		cBgBlue, cBgMagenta = "", ""
	}
}

func isTTY() bool {
	fi, err := os.Stdout.Stat()
	if err != nil {
		return false
	}
	return (fi.Mode() & os.ModeCharDevice) != 0
}

type uiPrinter struct {
	mu       sync.Mutex
	tty      bool
	lastLen  int
	lastDraw time.Time
	spinIdx  int
}

func newUIPrinter() *uiPrinter {
	return &uiPrinter{tty: isTTY()}
}

func (u *uiPrinter) clearLineLocked() {
	if u.tty && u.lastLen > 0 {
		fmt.Printf("\r%s\r", strings.Repeat(" ", u.lastLen))
		u.lastLen = 0
	}
}

func renderBar(pct float64, width int, fillColor string) string {
	if pct < 0 {
		pct = 0
	}
	if pct > 100 {
		pct = 100
	}
	filled := int((pct / 100.0) * float64(width))
	if filled > width {
		filled = width
	}
	empty := width - filled
	return fmt.Sprintf("%s[%s%s%s%s%s]%s",
		cDim,
		fillColor+cBold, strings.Repeat("█", filled),
		cDim, strings.Repeat("░", empty),
		cDim, cReset)
}

func (u *uiPrinter) Progress(stage string, pct float64, detail string, color string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	now := time.Now()
	if !u.tty {
		if now.Sub(u.lastDraw) < 2*time.Second && pct < 100 {
			return
		}
		u.lastDraw = now
		fmt.Printf("  %s%-10s%s %s %s%5.1f%%%s  %s\n",
			cBold+color, stage, cReset, renderBar(pct, 26, color), cBold+cWhite, pct, cReset, detail)
		return
	}
	if now.Sub(u.lastDraw) < 80*time.Millisecond && pct < 100 {
		return
	}
	u.lastDraw = now
	spin := []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}
	sp := spin[u.spinIdx%len(spin)]
	u.spinIdx++
	if pct >= 100 {
		sp = "✔"
	}
	line := fmt.Sprintf("  %s%s%s %s%-10s%s %s %s%5.1f%%%s  %s",
		color+cBold, sp, cReset,
		cBold+color, stage, cReset,
		renderBar(pct, 26, color),
		cBold+cWhite, pct, cReset,
		detail)
	pad := ""
	visLen := len(stage) + 46 + len(detail)
	if visLen < u.lastLen {
		pad = strings.Repeat(" ", u.lastLen-visLen)
	}
	u.lastLen = visLen
	fmt.Printf("\r%s%s", line, pad)
}

func (u *uiPrinter) FinishStage(stage string, ok bool, pct float64, detail string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.clearLineLocked()
	icon := cGreen + cBold + "✔" + cReset
	col := cGreen
	if !ok {
		icon = cYellow + cBold + "!" + cReset
		col = cYellow
	}
	fmt.Printf("  %s %s%-10s%s %s %s%5.1f%%%s  %s\n",
		icon, cBold+col, stage, cReset, renderBar(pct, 26, col), cBold+cWhite, pct, cReset, detail)
}

func (u *uiPrinter) Info(tag, color, msg string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.clearLineLocked()
	fmt.Printf("  %s[%s]%s %s\n", cBold+color, tag, cReset, msg)
}

func formatBytes(n int64) string {
	switch {
	case n >= 1024*1024:
		return fmt.Sprintf("%.2f MB", float64(n)/(1024*1024))
	case n >= 1024:
		return fmt.Sprintf("%.1f KB", float64(n)/1024)
	default:
		return fmt.Sprintf("%d B", n)
	}
}

func printBanner() {
	fmt.Printf("\n%s%s╔══════════════════════════════════════════════════════════════════════════╗%s\n", cBold, cCyan, cReset)
	fmt.Printf("%s%s║%s  %s%sVMPStatic%s %s%sv2.0%s  %s│%s  Static VMProtect Unpacker • Auto IAT • Auto Devirt  %s%s║%s\n",
		cBold, cCyan, cReset,
		cBold, cWhite, cReset,
		cBold, cMagenta, cReset,
		cDim, cReset,
		cBold, cCyan, cReset)
	fmt.Printf("%s%s╚══════════════════════════════════════════════════════════════════════════╝%s\n\n", cBold, cCyan, cReset)
}

type cliConfig struct {
	inputPath        string
	outputPath       string
	noIAT            bool
	enableDevirt     bool
	noEmbedAnalysis  bool
	devirtDumpPath   string
	devirtPseudoPath string
	idaScriptPath    string
	devirtAsm        bool
	devirtFuncs      []uint32
	keepVMP          bool
	stripVMP         bool
	workers          int
	verbose          bool
	noColor          bool
	showHelp         bool
}

func printUsage() {
	printBanner()
	fmt.Printf(`%sUsage:%s
  vmpstatic [flags] <input.exe> [output.exe]

%sFlags:%s
  %s--no-iat%s                 Skip automatic IAT and OEP repair (enabled by default)
  %s--devirt%s                 Enable static auto-devirtualizer / de-mutator (.devirt + .decmpl + .pseudo + .c + IDA .py)
  %s--no-embed%s               Do not embed .decmpl / .pseudo analysis sections into the output PE
  %s--devirt-pseudo <path>%s   Write IDA/Hex-Rays-style C pseudocode to <path> ('-' for stdout; auto-saved with --devirt)
  %s--ida-script <path>%s      Write IDAPython annotation script to <path> (auto-saved with --devirt)
  %s--devirt-dump <path>%s     Write lifted VMIL SSA IR report to <path> ('-' for stdout)
  %s--devirt-asm%s             Print disassembled native code for devirtualized functions
  %s--devirt-funcs <rvas>%s    Comma-separated hex function RVAs to target (e.g. 0x1000,0x1030)
  %s--keep-vmp%s               Keep VMP sections in the output PE
  %s--strip-vmp%s              Force-strip VMP sections from the output PE
  %s--workers <N>%s            Parallel worker count (default: runtime.NumCPU())
  %s--no-color%s               Disable ANSI colors
  %s-v, --verbose%s            Verbose pipeline logging & timings
  %s-h, --help%s               Show this help message
`,
		cBold+cWhite, cReset,
		cBold+cWhite, cReset,
		cCyan, cReset, cCyan, cReset, cCyan, cReset, cCyan, cReset, cCyan, cReset, cCyan, cReset, cCyan, cReset, cCyan, cReset,
		cCyan, cReset, cCyan, cReset, cCyan, cReset, cCyan, cReset, cCyan, cReset, cCyan, cReset)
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
			cfg.enableDevirt = true
		case arg == "--no-embed":
			cfg.noEmbedAnalysis = true
		case arg == "--ida-script":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("--ida-script requires a path argument")
			}
			i++
			cfg.idaScriptPath = args[i]
		case strings.HasPrefix(arg, "--ida-script="):
			cfg.idaScriptPath = strings.TrimPrefix(arg, "--ida-script=")
		case arg == "--devirt-asm":
			cfg.devirtAsm = true
		case arg == "--keep-vmp":
			cfg.keepVMP = true
		case arg == "--strip-vmp":
			cfg.stripVMP = true
		case arg == "--no-color":
			cfg.noColor = true
		case arg == "-v" || arg == "--verbose":
			cfg.verbose = true
		case arg == "--devirt-dump":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("--devirt-dump requires a path argument (or '-' for stdout)")
			}
			i++
			cfg.devirtDumpPath = args[i]
		case strings.HasPrefix(arg, "--devirt-dump="):
			cfg.devirtDumpPath = strings.TrimPrefix(arg, "--devirt-dump=")
		case arg == "--devirt-pseudo" || arg == "--pseudo":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("--devirt-pseudo requires a path argument (or '-' for stdout)")
			}
			i++
			cfg.devirtPseudoPath = args[i]
		case strings.HasPrefix(arg, "--devirt-pseudo="):
			cfg.devirtPseudoPath = strings.TrimPrefix(arg, "--devirt-pseudo=")
		case strings.HasPrefix(arg, "--pseudo="):
			cfg.devirtPseudoPath = strings.TrimPrefix(arg, "--pseudo=")
		case arg == "--devirt-funcs":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("--devirt-funcs requires a comma-separated list of hex RVAs")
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
				return nil, fmt.Errorf("--workers requires a positive integer")
			}
			i++
			n, err := strconv.Atoi(args[i])
			if err != nil || n < 1 {
				return nil, fmt.Errorf("invalid --workers value %q", args[i])
			}
			cfg.workers = n
		case strings.HasPrefix(arg, "--workers="):
			val := strings.TrimPrefix(arg, "--workers=")
			n, err := strconv.Atoi(val)
			if err != nil || n < 1 {
				return nil, fmt.Errorf("invalid --workers value %q", val)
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

func defaultPseudoPath(outPE string) string {
	lower := strings.ToLower(outPE)
	for _, ext := range []string{".exe", ".dll", ".sys"} {
		if strings.HasSuffix(lower, ext) {
			return outPE[:len(outPE)-len(ext)] + "_devirt.c"
		}
	}
	return outPE + "_devirt.c"
}

func defaultIDAScriptPath(outPE string) string {
	lower := strings.ToLower(outPE)
	for _, ext := range []string{".exe", ".dll", ".sys"} {
		if strings.HasSuffix(lower, ext) {
			return outPE[:len(outPE)-len(ext)] + "_ida.py"
		}
	}
	return outPE + "_ida.py"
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
		initColors(false)
		fmt.Fprintf(os.Stderr, "%s[ERROR]%s %v\n\n", cBold+cRed, cReset, err)
		printUsage()
		os.Exit(2)
	}
	initColors(cfg.noColor)
	if cfg.showHelp {
		printUsage()
		return
	}

	printBanner()
	ui := newUIPrinter()
	tStart := time.Now()

	raw, err := os.ReadFile(cfg.inputPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "%s[ERROR]%s Failed reading %q: %v\n", cBold+cRed, cReset, cfg.inputPath, err)
		os.Exit(1)
	}

	// Stage 1: Parse PE & check if this is a PyInstaller bundle wrapping embedded VMP payloads!
	ui.Progress("ANALYZE", 15, fmt.Sprintf("Parsing PE headers (%s)...", formatBytes(int64(len(raw)))), cCyan)
	img, err := pe.Parse(raw)
	if err != nil {
		fmt.Fprintf(os.Stderr, "\n%s[ERROR]%s Failed parsing PE %q: %v\n", cBold+cRed, cReset, cfg.inputPath, err)
		os.Exit(1)
	}
	vmpInfo := img.ClassifyVMP()

	if len(vmpInfo.VMPIndices) == 0 && !vmpInfo.HasPacker && !vmpInfo.HasImportProt {
		if isPyI, payloads := unpack.ExtractPyInstallerVMPPayloads(raw); isPyI && len(payloads) > 0 {
			ui.FinishStage("ANALYZE", true, 100, fmt.Sprintf("%s%s%s  PyInstaller Bundle │ %s │ Found %s%d%s embedded VMP payload(s)!",
				cBold+cWhite, filepath.Base(cfg.inputPath), cReset, formatBytes(int64(len(raw))),
				cGreen+cBold, len(payloads), cReset))
			outDir := strings.TrimSuffix(cfg.outputPath, filepath.Ext(cfg.outputPath)) + "_extracted"
			if mkErr := os.MkdirAll(outDir, 0755); mkErr != nil {
				fmt.Fprintf(os.Stderr, "%s[ERROR]%s mkdir %q: %v\n", cBold+cRed, cReset, outDir, mkErr)
				os.Exit(1)
			}
			for pi, pl := range payloads {
				safe := strings.NewReplacer("\\", "_", "/", "_", " ", "_").Replace(pl.Name)
				ext := ".exe"
				if pImg, pErr := pe.Parse(pl.Data); pErr == nil && pImg.IsDLL {
					ext = ".dll"
				}
				base := strings.TrimSuffix(safe, filepath.Ext(safe))
				subOut := filepath.Join(outDir, base+"_recovered"+ext)
				ui.Info("PAYLOAD", cCyan, fmt.Sprintf("[%d/%d] Processing embedded VMP target %s%s%s (%s) → %s",
					pi+1, len(payloads), cBold+cWhite, pl.Name, cReset, formatBytes(int64(len(pl.Data))), subOut))
				subCfg := *cfg
				subCfg.inputPath = pl.Name
				subCfg.outputPath = subOut
				subCfg.devirtDumpPath = ""
				subCfg.devirtPseudoPath = ""
				subCfg.idaScriptPath = ""
				if pErr := processPEBytes(&subCfg, pl.Data, ui); pErr != nil {
					fmt.Fprintf(os.Stderr, "%s[WARN]%s Payload %s failed: %v\n", cBold+cYellow, cReset, pl.Name, pErr)
				}
			}
			return
		}
	}

	if err := processPEBytes(cfg, raw, ui); err != nil {
		fmt.Fprintf(os.Stderr, "\n%s[ERROR]%s %v\n", cBold+cRed, cReset, err)
		os.Exit(1)
	}
	_ = tStart
}

func processPEBytes(cfg *cliConfig, raw []byte, ui *uiPrinter) error {
	tStart := time.Now()
	img, err := pe.Parse(raw)
	if err != nil {
		return fmt.Errorf("failed parsing PE %q: %w", cfg.inputPath, err)
	}
	vmpInfo := img.ClassifyVMP()

	arch := "x86 (PE32)"
	if img.Is64 {
		arch = "x64 (PE32+)"
	}
	if img.IsDLL {
		arch += " DLL"
	}
	var vmpNames []string
	for _, idx := range vmpInfo.VMPIndices {
		if idx >= 0 && idx < len(img.Sections) {
			vmpNames = append(vmpNames, strings.TrimRight(img.Sections[idx].Name, "\x00"))
		}
	}
	packedOrigCount := 0
	for _, idx := range vmpInfo.OrigIndices {
		if idx >= 0 && idx < len(img.Sections) && img.Sections[idx].SizeOfRawData == 0 && img.Sections[idx].VirtualSize > 0 {
			packedOrigCount++
		}
	}

	protBadges := []string{}
	if vmpInfo.HasPacker {
		protBadges = append(protBadges, cYellow+"PACKED"+cReset)
	}
	if vmpInfo.HasImportProt {
		protBadges = append(protBadges, cMagenta+"IAT-PROT"+cReset)
	}
	if len(vmpNames) > 0 && !vmpInfo.HasPacker && !vmpInfo.HasImportProt {
		protBadges = append(protBadges, cCyan+"VIRT/MUT"+cReset)
	}
	if len(protBadges) == 0 {
		protBadges = append(protBadges, cDim+"NONE"+cReset)
	}

	ui.FinishStage("ANALYZE", true, 100, fmt.Sprintf("%s%s%s  %s │ %s │ ImageBase=%s0x%X%s │ EP=%s0x%X%s",
		cBold+cWhite, filepath.Base(cfg.inputPath), cReset,
		arch, formatBytes(int64(len(raw))),
		cCyan, img.ImageBase, cReset,
		cYellow, img.EntryPoint, cReset))

	if len(vmpNames) > 0 {
		ui.Info("DETECT", cMagenta, fmt.Sprintf("VMProtect %s%s%s  │  Sections: %s%s%s  │  Flags: %s  │  Outer Imports: %d",
			cBold+cWhite, vmpInfo.VersionHint, cReset,
			cYellow, strings.Join(vmpNames, ", "), cReset,
			strings.Join(protBadges, " + "), len(img.Imports)))
	}

	// Stage 2: Unpack
	tUnpack := time.Now()
	totalPackedTarget := packedOrigCount
	if totalPackedTarget == 0 {
		totalPackedTarget = len(vmpInfo.OrigIndices)
	}
	ui.Progress("UNPACK", 5, "Launching static VMProtect loader...", cBlue)

	unpackRes, err := unpack.Unpack(img, unpack.Options{
		Verbose: cfg.verbose,
		OnProgress: func(steps uint64, unpackedSecs int, writtenSlots int) {
			// Estimate progress smoothly from unpacked sections (0..70%) + IAT slot writes (70..95%)
			pct := 5.0
			if totalPackedTarget > 0 {
				secFrac := float64(unpackedSecs) / float64(totalPackedTarget+1)
				if secFrac > 1.0 {
					secFrac = 1.0
				}
				pct = 10.0 + secFrac*65.0
			}
			if writtenSlots > 10 {
				slotBonus := float64(writtenSlots) / 40.0
				if slotBonus > 23.0 {
					slotBonus = 23.0
				}
				pct += slotBonus
			}
			if pct > 98.0 {
				pct = 98.0
			}
			elapsed := time.Since(tUnpack).Seconds()
			mips := 0.0
			if elapsed > 0.01 {
				mips = float64(steps) / elapsed / 1e6
			}
			ui.Progress("UNPACK", pct, fmt.Sprintf("%.1fM ops (%.0f MIPS) │ secs=%d │ slots=%d",
				float64(steps)/1e6, mips, unpackedSecs, writtenSlots), cBlue)
		},
	})
	if err != nil {
		return fmt.Errorf("unpacking failed: %w", err)
	}
	workImg := unpackRes.Image
	vmpInfo = unpackRes.VMPInfo

	unpackPct := 100.0
	if packedOrigCount > 0 && len(unpackRes.DecompSecs) < packedOrigCount {
		unpackPct = 100.0 * float64(len(unpackRes.DecompSecs)) / float64(packedOrigCount)
	}
	oepTag := fmt.Sprintf("%s0x%X%s", cGreen+cBold, unpackRes.OEP, cReset)
	if unpackRes.OEP == 0 {
		oepTag = cYellow + "unchanged" + cReset
	}
	ui.FinishStage("UNPACK", true, unpackPct, fmt.Sprintf("ver=%s%s%s method=%s │ decompressed=%s%d%s secs │ OEP=%s │ %s",
		cBold+cWhite, unpackRes.Version, cReset, unpackRes.Method,
		cGreen+cBold, len(unpackRes.DecompSecs), cReset,
		oepTag, cDim+time.Since(tUnpack).Round(time.Millisecond).String()+cReset))

	// Stage 3: Auto IAT Fixer + OEP Recovery
	var addRelocs []pe.RelocFixup
	var iatRes *iat.FixResult
	canStripVMP := false
	iatRecoveryPct := 100.0
	if !cfg.noIAT {
		tIAT := time.Now()
		ui.Progress("IAT FIX", 25, fmt.Sprintf("Scanning & resolving encrypted import thunks (%d workers)...", cfg.workers), cMagenta)
		iatRes, err = iat.Fix(workImg, unpackRes, iat.FixOptions{
			Workers:  cfg.workers,
			StripVMP: !cfg.keepVMP,
			Verbose:  cfg.verbose,
		})
		if err != nil {
			ui.FinishStage("IAT FIX", false, 0, fmt.Sprintf("warning: %v", err))
		} else if iatRes != nil {
			addRelocs = append(addRelocs, iatRes.AddedRelocs...)
			canStripVMP = iatRes.CanStripVMP
			totalSites := iatRes.PatchedSites + iatRes.DirectSlots + iatRes.UnresolvedSites
			if totalSites > 0 {
				iatRecoveryPct = 100.0 * float64(iatRes.PatchedSites+iatRes.DirectSlots) / float64(totalSites)
			}
			if iatRes.Fixed {
				ui.FinishStage("IAT FIX", true, iatRecoveryPct,
					fmt.Sprintf("imports=%s%d%s (%d DLLs) │ patched=%s%d%s direct=%d unres=%d │ OEP=%s0x%X%s │ %s",
						cGreen+cBold, iatRes.TotalImports, cReset, iatRes.DLLCount,
						cCyan+cBold, iatRes.PatchedSites, cReset, iatRes.DirectSlots, iatRes.UnresolvedSites,
						cGreen+cBold, iatRes.OEP, cReset,
						cDim+time.Since(tIAT).Round(time.Millisecond).String()+cReset))
			} else {
				ui.FinishStage("IAT FIX", true, 100,
					fmt.Sprintf("intact (%d imports, OEP=0x%X) │ %s",
						iatRes.TotalImports, iatRes.OEP, cDim+time.Since(tIAT).Round(time.Millisecond).String()+cReset))
			}
		}
	}

	// Stage 4: Static Auto Devirtualizer / De-Mutator
	runDevirt := cfg.enableDevirt || cfg.devirtDumpPath != "" || cfg.devirtPseudoPath != "" || cfg.devirtAsm || len(cfg.devirtFuncs) > 0
	var devirtRes *devirt.Result
	devirtPct := 0.0
	if runDevirt {
		tDevirt := time.Now()
		// Build StubVA -> "DLL!API" map from WinEnv so VMP-internal IAT thunks resolve to real names in pseudocode!
		var stubNames map[uint64]string
		if unpackRes != nil && unpackRes.WinEnv != nil && len(unpackRes.WinEnv.StubToAPI) > 0 {
			stubNames = make(map[uint64]string, len(unpackRes.WinEnv.StubToAPI))
			for va, api := range unpackRes.WinEnv.StubToAPI {
				if api.ByOrdinal || api.Name == "" {
					stubNames[va] = fmt.Sprintf("%s!#%d", api.DLL, api.Ordinal)
				} else {
					stubNames[va] = fmt.Sprintf("%s!%s", api.DLL, api.Name)
				}
			}
		}
		ui.Progress("DEVIRT", 5, fmt.Sprintf("Discovering virtualized/mutated functions (%d workers)...", cfg.workers), cYellow)
		devirtRes, err = devirt.Run(workImg, vmpInfo, devirt.Options{
			EnablePatch: cfg.enableDevirt,
			FilterRVAs:  cfg.devirtFuncs,
			Workers:     cfg.workers,
			Verbose:     cfg.verbose,
			StubNames:   stubNames,
			OnProgress: func(done, total, verified, patched int, rva uint32, kind devirt.FuncKind) {
				pct := 100.0 * float64(done) / float64(maxInt(total, 1))
				ui.Progress("DEVIRT", pct, fmt.Sprintf("funcs %d/%d │ verified=%d │ last=%s@0x%X",
					done, total, verified, kind.String(), rva), cYellow)
			},
		})
		if err != nil {
			ui.FinishStage("DEVIRT", false, 0, fmt.Sprintf("warning: %v", err))
		} else if devirtRes != nil {
			if devirtRes.Discovered > 0 {
				devirtPct = 100.0 * float64(devirtRes.Complete) / float64(devirtRes.Discovered)
			} else {
				devirtPct = 100.0
			}
			ui.FinishStage("DEVIRT", true, devirtPct,
				fmt.Sprintf("discovered=%s%d%s │ lifted=%d complete=%s%d%s │ verified=%s%d%s patched=%s%d%s │ %s",
					cWhite+cBold, devirtRes.Discovered, cReset,
					devirtRes.Lifted,
					cCyan+cBold, devirtRes.Complete, cReset,
					cGreen+cBold, devirtRes.Verified, cReset,
					cGreen+cBold, devirtRes.Patched, cReset,
					cDim+time.Since(tDevirt).Round(time.Millisecond).String()+cReset))

			// Embed non-intrusive analysis sections (.decmpl recompiled shadow code + .pseudo C pseudocode)
			// directly into the PE so IDA/Ghidra & AI tools have everything self-contained in one binary
			// without touching runtime execution!
			var decmplRVA, pseudoRVA uint32
			var shadowOffsets map[uint32]uint32
			var shadowCount int
			if cfg.enableDevirt && !cfg.noEmbedAnalysis && devirtRes.Discovered > 0 {
				decmplRVA, pseudoRVA, shadowOffsets, shadowCount = devirt.EmbedAnalysisSections(workImg, devirtRes)
				if decmplRVA != 0 || pseudoRVA != 0 {
					ui.Info("EMBED", cCyan, fmt.Sprintf("Injected PE analysis sections: .decmpl @ 0x%X (%d shadow funcs) │ .pseudo @ 0x%X (%s, non-exec)",
						workImg.ImageBase+uint64(decmplRVA), shadowCount,
						workImg.ImageBase+uint64(pseudoRVA), formatBytes(int64(len(devirtRes.PseudocodeText)))))
				}
			}

			// Emit Hex-Rays / IDA-style C pseudocode automatically whenever --devirt or --devirt-pseudo is used!
			pseudoPath := cfg.devirtPseudoPath
			if pseudoPath == "" && cfg.enableDevirt && devirtRes.Discovered > 0 {
				pseudoPath = defaultPseudoPath(cfg.outputPath)
			}
			if pseudoPath != "" && devirtRes.PseudocodeText != "" {
				if pseudoPath == "-" {
					fmt.Print(devirtRes.PseudocodeText)
				} else {
					if werr := os.WriteFile(pseudoPath, []byte(devirtRes.PseudocodeText), 0644); werr != nil {
						fmt.Fprintf(os.Stderr, "%s[ERROR]%s Writing pseudocode %q: %v\n", cBold+cRed, cReset, pseudoPath, werr)
						os.Exit(1)
					}
					ui.Info("PSEUDO", cGreen, fmt.Sprintf("Wrote IDA-style C pseudocode to %s%s%s (%s, %d funcs)",
						cWhite, pseudoPath, cReset, formatBytes(int64(len(devirtRes.PseudocodeText))), devirtRes.Lifted))
				}
			}

			// Emit IDAPython helper script to import all comments + name every .decmpl shadow function in IDA Pro!
			idaPath := cfg.idaScriptPath
			if idaPath == "" && cfg.enableDevirt && devirtRes.Discovered > 0 {
				idaPath = defaultIDAScriptPath(cfg.outputPath)
			}
			if idaPath != "" && len(devirtRes.Funcs) > 0 {
				script := devirt.FormatIDAPythonScript(devirtRes.Funcs, workImg, stubNames, decmplRVA, shadowOffsets)
				if werr := os.WriteFile(idaPath, []byte(script), 0644); werr != nil {
					fmt.Fprintf(os.Stderr, "%s[ERROR]%s Writing IDA script %q: %v\n", cBold+cRed, cReset, idaPath, werr)
					os.Exit(1)
				}
				ui.Info("IDA PY", cMagenta, fmt.Sprintf("Wrote IDAPython script to %s%s%s (%d annotations, %d .decmpl funcs)",
					cWhite, idaPath, cReset, devirtRes.Lifted, shadowCount))
			}

			if cfg.devirtDumpPath != "" {
				if cfg.devirtDumpPath == "-" {
					fmt.Print(devirtRes.ReportText)
				} else {
					if werr := os.WriteFile(cfg.devirtDumpPath, []byte(devirtRes.ReportText), 0644); werr != nil {
						fmt.Fprintf(os.Stderr, "%s[ERROR]%s Writing --devirt-dump %q: %v\n", cBold+cRed, cReset, cfg.devirtDumpPath, werr)
						os.Exit(1)
					}
					ui.Info("REPORT", cCyan, fmt.Sprintf("Wrote VMIL IR dump to %s%s%s (%s)",
						cWhite, cfg.devirtDumpPath, cReset, formatBytes(int64(len(devirtRes.ReportText)))))
				}
			}

			if cfg.devirtAsm {
				for _, cf := range devirtRes.Funcs {
					if cf == nil || cf.IR == nil || len(cf.Code) == 0 {
						continue
					}
					baseVA := workImg.ImageBase + uint64(cf.DevirtRVA)
					if cf.DevirtRVA == 0 {
						baseVA = workImg.ImageBase + uint64(cf.IR.EntryRVA)
					}
					fmt.Printf("\n%s; --- %s (%s) verified=%v patched=%v (%d bytes) ---%s\n",
						cBold+cCyan, fmt.Sprintf("sub_%x", workImg.ImageBase+uint64(cf.IR.EntryRVA)),
						cf.IR.Kind.String(), cf.Verified, cf.Patched, len(cf.Code), cReset)
					fmt.Print(devirt.FormatAsm(cf.IR, cf.Code, baseVA))
				}
			}
		}
	}

	// Stage 5: Decide VMP section stripping policy & serialize clean runnable PE
	ui.Progress("REBUILD", 60, "Repacking PE sections, headers & relocations...", cGreen)
	var stripIndices []int
	switch {
	case cfg.stripVMP:
		stripIndices = vmpInfo.VMPIndices
	case cfg.keepVMP:
		stripIndices = nil
	default:
		if canStripVMP && (devirtRes == nil || devirtRes.Discovered == 0 || devirtRes.Patched == devirtRes.Discovered) {
			stripIndices = vmpInfo.VMPIndices
		}
	}

	outBytes, err := workImg.Serialize(pe.RebuildOptions{
		StripVMPIndices:           stripIndices,
		AddRelocs:                 addRelocs,
		ClearDynamicBaseIfNoReloc: true,
	})
	if err != nil {
		return fmt.Errorf("serializing output PE: %w", err)
	}

	if err := os.WriteFile(cfg.outputPath, outBytes, 0755); err != nil {
		return fmt.Errorf("writing %q: %w", cfg.outputPath, err)
	}
	ui.FinishStage("REBUILD", true, 100, fmt.Sprintf("wrote %s%s%s (%s, strippedVMP=%d)",
		cWhite+cBold, cfg.outputPath, cReset, formatBytes(int64(len(outBytes))), len(stripIndices)))

	// Final Colorful Recovery Summary Card
	totalElapsed := time.Since(tStart).Round(time.Millisecond)
	printSummaryCard(cfg, raw, outBytes, workImg, unpackRes, iatRes, devirtRes, unpackPct, iatRecoveryPct, devirtPct, len(stripIndices), totalElapsed)
	return nil
}

func printSummaryCard(
	cfg *cliConfig,
	raw, outBytes []byte,
	workImg *pe.Image,
	unpackRes *unpack.Result,
	iatRes *iat.FixResult,
	devirtRes *devirt.Result,
	unpackPct, iatPct, devirtPct float64,
	strippedVMP int,
	elapsed time.Duration,
) {
	// Overall weighted recovery score
	scoreSum := unpackPct
	scoreN := 1.0
	if iatRes != nil && (iatRes.Fixed || iatRes.TotalImports > 0) {
		scoreSum += iatPct
		scoreN++
	}
	if devirtRes != nil && devirtRes.Discovered > 0 {
		scoreSum += devirtPct
		scoreN++
	}
	overall := scoreSum / scoreN

	fmt.Printf("\n%s%s┌─────────────────────────── RECOVERY SUMMARY ────────────────────────────┐%s\n", cBold, cCyan, cReset)
	fmt.Printf("%s│%s  %-16s %s%s%s (%s → %s)\n",
		cCyan, cReset, "Output PE:", cBold+cWhite, cfg.outputPath, cReset,
		formatBytes(int64(len(raw))), formatBytes(int64(len(outBytes))))
	fmt.Printf("%s│%s  %-16s %s0x%08X%s  │  Sections: %d  │  Stripped VMP: %d\n",
		cCyan, cReset, "EntryPoint (OEP):", cBold+cGreen, workImg.EntryPoint, cReset,
		len(workImg.Sections)-strippedVMP, strippedVMP)
	fmt.Printf("%s│%s  %-16s %s %s%5.1f%%%s  (%d sections decompressed)\n",
		cCyan, cReset, "Unpack:", renderBar(unpackPct, 20, cBlue), cBold+cWhite, unpackPct, cReset,
		len(unpackRes.DecompSecs))
	if iatRes != nil {
		fmt.Printf("%s│%s  %-16s %s %s%5.1f%%%s  (%d APIs / %d DLLs, %d sites patched, %d unres)\n",
			cCyan, cReset, "IAT Recovery:", renderBar(iatPct, 20, cMagenta), cBold+cWhite, iatPct, cReset,
			iatRes.TotalImports, iatRes.DLLCount, iatRes.PatchedSites, iatRes.UnresolvedSites)
	}
	if devirtRes != nil {
		fmt.Printf("%s│%s  %-16s %s %s%5.1f%%%s  (%d/%d lifted, %d verified, %d patched)\n",
			cCyan, cReset, "Devirt:", renderBar(devirtPct, 20, cYellow), cBold+cWhite, devirtPct, cReset,
			devirtRes.Complete, devirtRes.Discovered, devirtRes.Verified, devirtRes.Patched)
	}
	overallCol := cGreen
	if overall < 80 {
		overallCol = cYellow
	}
	fmt.Printf("%s│%s  %-16s %s %s%5.1f%%%s  │  Total Time: %s%v%s\n",
		cCyan, cReset, "Overall:", renderBar(overall, 20, overallCol), cBold+overallCol, overall, cReset,
		cBold+cWhite, elapsed, cReset)
	fmt.Printf("%s%s└─────────────────────────────────────────────────────────────────────────┘%s\n\n", cBold, cCyan, cReset)
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
