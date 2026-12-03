# Scheda Quantizzazione Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Una scheda che elenca i modelli della cartella e quantizza quelli f16/bf16 in i8x, q8p o q6p.

**Architecture:** `QuantI8x` (motore) impara `--list` e `--format`; `FiboCore` costruisce righe, nomi, voce `custom.json` e passi; `QuantizeView` li mostra. L'app non collega librerie del motore.

**Tech Stack:** Swift 5.9, SwiftUI, XCTest, swift-argument-parser, NNC/ModelZoo.

**Spec:** `docs/superpowers/specs/2026-12-03-quantization-tab-design.md`

## Global Constraints
- Motore: `~/Software developement/DT Hub/Developer-krea2/fork-vae`; esportare come `Third-party/…0031-*.patch`. Non committare la modifica preesistente a `Package.resolved`.
- App: ramo nuovo `quantize-tab` da `main`. Nessun push, merge o release senza richiesta.
- Testi dell'interfaccia in inglese, come le altre schede.
- Formati esatti: `i8x`, `q8p`, `q6p`. L'originale non si modifica mai.
- Senza `--format`, `QuantI8x` produce gli stessi codec di oggi.
- Le prove reali scrivono in una cartella di prova, non in `/Volumes/LLM-VLM/Models`.

## Review Focus
- Annullamento o errore a metà: nessun `.partial` registrato, `custom.json` intatto (Task 3).
- File di destinazione già esistente: serve conferma (Task 3).
- `custom.json` illeggibile: elenco con errore, file non toccato (Task 2).
- Voce di `custom.json` con file mancante: riga "missing", nessun pulsante (Task 2).
- File corrotto o non sqlite nella cartella: `--list` lo riporta senza fermare l'elenco (Task 1).

---

### Task 1: QuantI8x `--list` e `--format`

**Files:** Modify `fork-vae/Apps/QuantI8x/Quantizer.swift`, `fork-vae/Package.swift` (aggiungere `ModelZoo` se non arriva da `Diffusion`).

**Interfaces — Produces:**
- `QuantI8x --list <dir>`: stampa su stdout un array JSON, un elemento per ogni `.ckpt` per cui `ModelZoo.specificationForModel` risponde (con `ModelZoo.externalUrls = [dir]`):
  `{"file","name","version","codecs":[String],"formats":[String],"error":String?,"specification":{…snake_case}}`
  `codecs`: insieme tra `q4p,q5p,q6p,q7p,q8p,i8x` trovati con `Store.codec(for:)` (vuoto = non quantizzato; ezm7/fpzip/zip ignorati).
  `formats`: `[]` per ltx2, ltx2.3, LongCat, minimax_h3; `["i8x"]` per kandinsky_sr; altrimenti `["i8x","q8p","q6p"]`.
- `QuantI8x -i IN -m VERSION -o OUT [--format i8x|q8p|q6p]`: `-i/-m/-o` diventano opzionali nel parser, obbligatori senza `--list`.

- [ ] **Step 1:** Implementare `--list`. File illeggibile: elemento con `error`, `formats: []`.
- [ ] **Step 2:** Implementare `--format` con un solo punto di sostituzione usato da tutte le scritture quantizzate. Esclusioni (FP16, FP32, solo ezm7) invariate. Se la regola assegna una codifica q*/i8x:
```swift
let secondary = key.contains("ada_ln") || key.contains("adaln") || shape.count == 4
// i8x -> .i8x ; q8p -> .q8p ; q6p -> secondary ? .q8p : .q6p  (sempre insieme a .ezm7)
```
  Eccezione H3 Image: con `i8x` le chiavi `adaln` restano q8p. Con `--format` insieme a `--text-encoder`: errore.
- [ ] **Step 3:** Tensore non leggibile: errore con il nome della chiave, uscita ≠ 0 (anche nel ramo Kandinsky). A fine scrittura riaprire OUT e fallire se `keys.count` differisce da IN.
- [ ] **Step 4:** `swift build -c release --product QuantI8x` → "Build complete".
- [ ] **Step 5:** Verifica: `QuantI8x --list /Volumes/LLM-VLM/Models` mostra `serenity_…_f16.ckpt` con `codecs: []` e `kromoss_i8x.ckpt` con `["i8x"]` (o con anche q8p). In una cartella di prova con un `.ckpt` fatto di testo: elemento con `error`.
- [ ] **Step 6:** Verifica di non regressione: quantizzare un f16 piccolo disponibile con il binario vecchio e il nuovo senza `--format`; `sqlite3 OUT "select name,type>>32 from tensors order by 1"` identico.
- [ ] **Step 7:** Commit nel motore, `git format-patch -1` in `Third-party/` accanto allo 0030; aggiornare il conteggio in `NOTICE.md`.

### Task 2: Righe dell'elenco (FiboCore)

**Files:** Create `Sources/FiboCore/Quantization.swift`, `Tests/FiboCoreTests/QuantizationTests.swift`.

**Interfaces — Produces:**
```swift
enum QuantFormat: String, CaseIterable { case i8x, q8p, q6p }
struct QuantRow: Identifiable { var id: String { file }; file, name, version: String; bytes: Int64
  var status: Status; var formats: [QuantFormat]; var specification: Data }
enum QuantRow.Status: Equatable { case unquantized, quantized([String]), unsupported(String), missing }
static func Quantization.rows(listing: Data, customJSON: Data?, folder: URL) throws -> [QuantRow]
static func Quantization.isVerified(version: String, format: QuantFormat) -> Bool
static func Quantization.outputName(for file: String, format: QuantFormat) -> String
```

- [ ] **Step 1:** Test:
```swift
XCTAssertEqual(Quantization.outputName(for: "a_bf16_dt8_f16.ckpt", format: .q6p), "a_bf16_dt8_q6p.ckpt")
XCTAssertEqual(Quantization.outputName(for: "a_bf16.ckpt", format: .i8x), "a_i8x.ckpt")
XCTAssertEqual(Quantization.outputName(for: "a.ckpt", format: .q8p), "a_q8p.ckpt")
XCTAssertTrue(Quantization.isVerified(version: "fibo2", format: .i8x))
XCTAssertFalse(Quantization.isVerified(version: "fibo2", format: .q6p))
```
  più: `testRowStatuses` (codecs `[]` → unquantized; `["i8x"]` → quantized; formats `[]` → unsupported; voce custom senza file → missing; voce custom con file ma non nel listing → unsupported), `testBytesIncludeTensordata`, `testNameComesFromCustomJSON`, `testUnreadableCustomJSONThrows`.
  `isVerified` è vero solo per i8x con `fibo2`, `ming_image`, `kandinsky_sr`.
- [ ] **Step 2:** `swift test --filter QuantizationTests` → FAIL.
- [ ] **Step 3:** Implementare. Ordine: unquantized prima, poi per nome.
- [ ] **Step 4:** Stesso comando → PASS.
- [ ] **Step 5:** `git add Sources/FiboCore/Quantization.swift Tests/FiboCoreTests/QuantizationTests.swift docs && git commit -m "Quantization tab: model rows"`

### Task 3: Passi di quantizzazione

**Files:** Modify `Sources/FiboCore/Quantization.swift`, il suo test.

**Interfaces — Consumes:** Task 1 CLI; `QuantRow`; `WorkStep`; `CustomJSON.register`. **Produces:**
```swift
struct QuantizeJob { row: QuantRow; format: QuantFormat; models, work, helpers: URL; overwrite: Bool }
static func Quantization.customJSONEntry(for job: QuantizeJob) throws -> [String: Any]
static func Quantization.steps(_ job: QuantizeJob) -> [WorkStep]
```

- [ ] **Step 1:** Test con un `QuantI8x` finto (script, come in `KandinskySRConversionTests`):
  - `testEntryCopiesSpecificationWithNewFileAndName`: `file == "m_q6p.ckpt"`, `name == "M (q6p)"`, `version` e `autoencoder` invariati.
  - `testRunsQuantizerOnPartialThenRenamesAndRegisters`: argomenti `-i m_f16.ckpt -m <version> -o m_q6p.ckpt.partial --format q6p`; originale invariato.
  - `testFailureRemovesPartialAndLeavesCustomJSON`, `testCancellationRemovesPartial`.
  - `testExistingOutputThrowsWithoutOverwrite`.
  - `testInsufficientSpaceThrows` (spazio libero < dimensione originale; iniettabile nel job).
- [ ] **Step 2:** `swift test --filter QuantizationTests` → FAIL.
- [ ] **Step 3:** Implementare. Gli step sono `alwaysRun` (nessuna ripresa tra run). Kandinsky: `--format i8x` va bene perché ha il suo ramo.
- [ ] **Step 4:** Test → PASS.
- [ ] **Step 5:** Commit `"Quantization tab: quantize and register"`.

### Task 4: La scheda e la build

**Files:** Create `Sources/FiboConverter/QuantizeView.swift`; Modify `Sources/FiboConverter/ContentView.swift` (tab "Quantize" dopo "Kandinsky ImageSR"), `Scripts/build-app.sh` (`FORK` predefinito → `…/fork-vae`), `README.md`.

**Interfaces — Consumes:** Task 2 e 3; `Settings.shared`, `Settings.helpersFolder`, `ModelsFolderRow`, `RunController`, `RunBox`.

- [ ] **Step 1:** Vista: elenco con nome, famiglia, dimensione, stato; righe unquantized evidenziate, con menu formato (le combinazioni non verificate hanno " (experimental)") e pulsante "Quantize"; conferma se il file esiste; "Refresh"; `--list` eseguito fuori dal thread principale; ricarica a fine lavoro. Una sola quantizzazione alla volta.
- [ ] **Step 2:** `swift test` → tutti PASS; `Scripts/build-app.sh` → "Built build/Model Converter.app".
- [ ] **Step 3:** Aprire l'app, controllare l'elenco sulla cartella reale (senza avviare quantizzazioni lì).
- [ ] **Step 4:** Commit `"Quantization tab"`.

### Task 5: Prova reale

- [ ] **Step 1:** Cartella di prova su `/Volumes/LLM-VLM` con copia di `custom.json` e del modello Serenity f16; quantizzare nei tre formati dall'app.
- [ ] **Step 2:** `--list` sulla cartella: tre file nuovi con i codec attesi.
- [ ] **Step 3:** Generazione a parità di seed (f16, i8x, q8p, q6p): richiede di mettere i file dove il server li legge, quindi chiedere prima all'utente. Riportare i risultati; non marcare nuove coppie "verificate" senza il suo giudizio.
