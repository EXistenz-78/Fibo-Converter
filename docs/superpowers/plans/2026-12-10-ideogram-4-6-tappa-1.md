# Ideogram 4.6, tappa 1 (testo → immagine): piano di implementazione

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** convertire Ideogram 4.6 dev con Model Converter e generare da testo, con la curva dei passi originale, sul server di DT Hub.

**Architecture:** il file resta un `ideogram_4` con in più il proiettore dei riferimenti (`__ref_proj__`), che serve subito a riconoscere la 4.6 e in tappa 2 all'editing: così non si riconverte. La conversione usa l'importatore Ideogram 4 e poi aggiunge i pesi nuovi. Il motore applica ai soli file 4.6 una griglia di sigma e un fattore di Shift per la risoluzione.

**Tech Stack:** Swift, SwiftPM, s4nnc (NNC), fork di draw-things-community (GPL-3.0), SwiftUI, XCTest.

**Spec:** `docs/superpowers/specs/2026-12-10-ideogram-4-6-design.md`

La tappa 2 (editing) avrà un piano proprio, dopo la verifica con immagini vere di questa.

## Percorsi

- `APP` = `~/Software developement/Fibo Converter` (ramo `ideogram-4-6`)
- `HUB` = `~/Software developement/DT Hub`
- `ENGINE` = `$HUB/Developer-krea2/fork-vae`: strumenti di conversione e patch. Ramo nuovo: `git switch -c ideogram-4-6 a5e388d` (la patch 0032; il commit i6x successivo non è nella serie). `Package.resolved` risulta modificato: non committarlo.
- `SERVER` = `$HUB/Developer-krea2/fork-dth`: HEAD staccato su `f4d03b0`, con **tutto il lavoro del server non committato**. Mai `checkout`, `reset`, `stash` o `clean` lì.

## Global Constraints

- Versione del modello: `ideogram_4`. Nessun nuovo caso di `ModelVersion`.
- 12 passi, guidance 1, Shift 1 = curva originale, sampler DDIM Trailing.
- Curva: `sigma_i = expit(1.25 + 2.25·ndtri(i/N))`, i da N a 0; correzione di risoluzione `0.25·ln(W·H/512²)`.
- Text encoder `qwen_3_vl_8b_instruct_q8p.ckpt`, VAE `flux_2_vae_f16.ckpt`.
- File di origine: `diffusion_pytorch_model-00001-of-00002.safetensors` (9_968_337_928 byte) e `-00002-of-00002` (8_595_041_952 byte), repo `ideogram-ai/Ideogram-4.6-dev`, cartella `transformer/`.
- Uscite: `ideogram_4_6_dev_f16.ckpt`, `ideogram_4_6_dev_i8x.ckpt`.
- L'app non contiene né scarica pesi; la licenza (non commerciale; commerciale solo sotto 1 milione di dollari annui) si accetta nella scheda.
- Niente push, release o modifiche a `/Applications` senza il via libera dell'utente.
- Commit con la riga `Co-Authored-By` della sessione.

## Review Focus

1. Ideogram 4 e 4 Fast: stessa curva e stesso Shift di prima (cambia solo il VAE). Test nel task 3.
2. "Resolution Dependent Shift" acceso nell'app: per la 4.6 va ignorato, non sommato. Test nel task 3.
3. Aggiunta dei pesi ripetuta (conversione ripresa): non deve sommare due volte gli indicatori. Test nel task 2.
4. In Downloads ci sono già i file di Fibo con **gli stessi nomi**: il browser rinomina i nuovi in `… (1).safetensors` o `…-1.safetensors` e vanno trovati lo stesso. Test nel task 4.
5. Text encoder o VAE assenti nella cartella modelli: la scheda lo dice prima di convertire. Test nel task 4.

---

### Task 1: Statistiche del VAE di Ideogram 4 (ENGINE)

**Files:**
- Modify: `Libraries/ModelZoo/Sources/ModelZoo.swift` (`latentsScalingForModel`, `case .ideogram4`)
- Modify: `Package.swift`
- Create: `Libraries/SwiftDiffusion/Tests/Ideogram46Tests.swift`

**Interfaces:**
- Produces: testTarget `Ideogram46Tests` (dipendenze `Diffusion`, `ModelOp`, `ModelZoo`, `NNC`; `path: "Libraries/SwiftDiffusion/Tests"`, `sources: ["Ideogram46Tests.swift"]`), usato dai task 2 e 3.

- [ ] **Step 1: ramo e test che fallisce**

```swift
func testIdeogram4LatentStatisticsAreOrderedByChannel() {
  let s = ModelZoo.latentsScalingForModel("ideogram_4_i8x.ckpt")
  XCTAssertEqual(s.mean?.count, 128)
  XCTAssertEqual(Array(s.mean!.prefix(8)),
    [0.01984364, 0.02583857, 0.01924137, 0.02578168, 0.10149707, 0.10190072, 0.07652984, 0.07993659])
  XCTAssertEqual(s.std?[0], 1.63933691)
  XCTAssertEqual(s.std?[1], 1.63732541)
}
```

- [ ] **Step 2:** `swift test --filter Ideogram46Tests` → FAIL (`mean[1]` vale 0.10149707).
- [ ] **Step 3:** riportare il commit ufficiale `fb309a61` di `drawthingsai/draw-things-community` (solo `ModelZoo.swift`, medie e deviazioni, con il suo commento): `gh api repos/drawthingsai/draw-things-community/commits/fb309a61 -H "Accept: application/vnd.github.patch"` in un file nello scratchpad, poi `git apply --3way`. Leggere la patch prima di applicarla.
- [ ] **Step 4:** `swift test --filter Ideogram46Tests` → PASS.
- [ ] **Step 5:** commit `Order the Ideogram 4 latent statistics by channel (upstream fb309a61)`.

### Task 2: Conversione 4.6 (ENGINE)

**Files:**
- Modify: `Libraries/SwiftDiffusion/Sources/Models/Ideogram4.swift`
- Create: `Libraries/ModelOp/Sources/Ideogram4_6Importer.swift`
- Modify: `Apps/ModelConverter/Converter.swift`
- Test: `Libraries/SwiftDiffusion/Tests/Ideogram46Tests.swift`

**Interfaces:**
- Produces:
  - `public func Ideogram4ReferenceProjector() -> (ModelWeightMapper, Model)`: `Dense(count: 4_608, name: "ref_latent_proj")` su ingresso a 512; mappa `ref_latent_proj.weight` / `.bias`.
  - `public func Ideogram4HasReferenceProjector(graph: DynamicGraph, filePath: String) -> Bool`: come `Ideogram4HasUnconditionalDiT`, sulla chiave `__ref_proj__[t-ref_latent_proj-0-0]`.
  - `public enum Ideogram4_6Importer { public static func addReferenceWeights(safetensors: String, ckpt: String) throws }`
  - `ModelConverter --ideogram-4-6 -f <safetensors unito> -n <nome> -o <cartella>`

- [ ] **Step 1: test che falliscono.** Un aiutante scrive in una cartella temporanea un safetensors F32 con `embed_image_indicator.weight` [2, 4608] (riga 0 = 0.5, riga 1 = 0.25), `reference_latent_indicator.weight` [2, 4608] (riga 0 = 0.125, riga 1 = 2), `ref_latent_proj.weight` [4608, 512] (tutto 0.5), `ref_latent_proj.bias` [4608] (tutto 1), e uno store con il tensore `indicator_embedding` FP16 [2, 4608] (riga 0 = 0.5, riga 1 = 0.25).

```swift
func testAddingReferenceWeightsFoldsTheIndicators() throws {
  try Ideogram4_6Importer.addReferenceWeights(safetensors: source.path, ckpt: ckpt.path)
  // indicator_embedding: embed_image_indicator + reference_latent_indicator[0]
  XCTAssertEqual(indicator[0, 0], 0.625)
  XCTAssertEqual(indicator[1, 0], 0.375)
  // __ref_proj__ bias: ref_latent_proj.bias + embed_image_indicator[0] + reference_latent_indicator[1]
  XCTAssertEqual(projectorBias[0], 3.5)
  XCTAssertEqual(projectorWeight[0, 0], 0.5)
  XCTAssertTrue(Ideogram4HasReferenceProjector(graph: DynamicGraph(), filePath: ckpt.path))
}

func testAddingReferenceWeightsTwiceThrowsAndChangesNothing() throws {
  try Ideogram4_6Importer.addReferenceWeights(safetensors: source.path, ckpt: ckpt.path)
  XCTAssertThrowsError(try Ideogram4_6Importer.addReferenceWeights(safetensors: source.path, ckpt: ckpt.path))
  XCTAssertEqual(indicator[0, 0], 0.625)
}

func testAnIdeogram4FileHasNoReferenceProjector() throws {
  XCTAssertFalse(Ideogram4HasReferenceProjector(graph: DynamicGraph(), filePath: ckpt.path))
}
```

- [ ] **Step 2:** `swift test --filter Ideogram46Tests` → non compila (simboli mancanti).
- [ ] **Step 3: implementare.** Somme in Float32, scrittura in FP16. Il proiettore si scrive con `store.write("ref_proj", model:)`; i pesi si caricano dal safetensors prima di scrivere. Se un tensore manca o ha forma diversa, errore che lo nomina, prima di toccare il ckpt. In `Converter.swift`, flag `--ideogram-4-6` (accanto a `--kandinsky-sr`): controlla che il file contenga `ref_latent_proj.weight`, esegue il normale `ModelImporter` (deve rilevare `.ideogram4`, altrimenti errore), poi `addReferenceWeights` sul ckpt prodotto.
- [ ] **Step 4:** `swift test --filter Ideogram46Tests` → PASS; `swift build -c release --product ModelConverter --product QuantI8x` → riesce.
- [ ] **Step 5:** commit `ModelConverter --ideogram-4-6: Ideogram 4.6 transformer with its reference projector`.

### Task 3: Curva dei passi (ENGINE)

**Files:**
- Create: `Libraries/SwiftDiffusion/Sources/Ideogram4_6Schedule.swift`
- Modify: `Libraries/LocalImageGenerator/Sources/LocalImageGenerator.swift` (il calcolo di `shift` prima di `let sampling = Sampling(…)`, circa riga 1660; `static func sampler`, accanto al ramo di `RFSigmaGridDiscretization`)
- Test: `Libraries/SwiftDiffusion/Tests/Ideogram46Tests.swift`

**Interfaces:**
- Consumes: `Ideogram4HasReferenceProjector(graph:filePath:)`.
- Produces:
  - `public enum Ideogram4_6Schedule`
  - `static func inverseNormalCDF(_ p: Double) -> Double`
  - `public static func sigmaGrid(steps: Int) -> [Double]` (`steps + 1` valori)
  - `public static let sigmaGrids: [Int: [Double]]` (da 1 a 100 passi)
  - `public static func shift(userShift: Double, pixels: Int) -> Double` = `userShift · (pixels / 512²)^0.25`

- [ ] **Step 1: test che falliscono** (valori calcolati con `statistics.NormalDist` di Python)

```swift
func testScheduleMatchesTheOfficialOne() {
  let expected = [0.999877, 0.987404, 0.968529, 0.9409, 0.901955, 0.848574, 0.7773,
                  0.684933, 0.569758, 0.433496, 0.283595, 0.134501, 0.0]
  let grid = Ideogram4_6Schedule.sigmaGrid(steps: 12)
  XCTAssertEqual(grid.count, 13)
  for (a, b) in zip(grid, expected) { XCTAssertEqual(a, b, accuracy: 2e-6) }
  XCTAssertEqual(Ideogram4_6Schedule.inverseNormalCDF(0.975), 1.959963984540054, accuracy: 1e-9)
}

func testResolutionIsAShiftFactor() {
  XCTAssertEqual(Ideogram4_6Schedule.shift(userShift: 1, pixels: 512 * 512), 1, accuracy: 1e-12)
  XCTAssertEqual(Ideogram4_6Schedule.shift(userShift: 1, pixels: 2048 * 2048), 2, accuracy: 1e-12)
  XCTAssertEqual(Ideogram4_6Schedule.shift(userShift: 3, pixels: 2048 * 2048), 6, accuracy: 1e-12)
}
```

- [ ] **Step 2:** `swift test --filter Ideogram46Tests` → non compila.
- [ ] **Step 3: implementare `Ideogram4_6Schedule`.** `inverseNormalCDF`: approssimazione di Acklam più un passo di Halley con `erfc`. I sigma sono limitati a `[1 - 1/(1+e^-7.5), 1 - 1/(1+e^9)]`; il primo (i = N) vale il limite superiore, 0.999877, l'ultimo esattamente 0 (il motore richiede che la griglia finisca a 0).
- [ ] **Step 4: collegare nel generatore.** La decisione è una funzione pura e testata, nello stesso file:
  `public static func appliesTo(version: ModelVersion, hasReferenceProjector: Bool) -> Bool` → vero solo per `.ideogram4` con proiettore.
  - Nel calcolo dello Shift il ramo 4.6 viene **prima** di quello del resolution dependent shift: `shift = Ideogram4_6Schedule.shift(userShift: Double(configuration.shift), pixels:)`, con le stesse dimensioni "tiled" usate dal ramo esistente, in pixel (`startWidth` è in unità da 64).
  - In `sampler(…)`: per la 4.6 con `scheduler == .samplerDefault` e `type == .dDIMTrailing`, `DDIMSampler` con `Denoiser.RFSigmaGridDiscretization(parameterization, objective:, grids: Ideogram4_6Schedule.sigmaGrids, stretchesFinestGrid: true)`. Gli altri sampler restano com'erano.

```swift
func testOnlyIdeogram46FilesChangeSchedule() {
  XCTAssertTrue(Ideogram4_6Schedule.appliesTo(version: .ideogram4, hasReferenceProjector: true))
  XCTAssertFalse(Ideogram4_6Schedule.appliesTo(version: .ideogram4, hasReferenceProjector: false))
  XCTAssertFalse(Ideogram4_6Schedule.appliesTo(version: .flux2, hasReferenceProjector: true))
}
```

  Il punto 2 del Review Focus si controlla leggendo il diff (il ramo 4.6 precede e non moltiplica il valore di `ModelZoo.shiftFor`) e nel task 5 generando due volte con l'opzione spenta e accesa: stesso seed, stessa immagine.
- [ ] **Step 5:** `swift test --filter Ideogram46Tests` → PASS; `swift build -c release --product draw-things-cli` → riesce.
- [ ] **Step 6:** commit `Ideogram 4.6: its logit-normal sigma schedule, resolution as a shift factor`.

### Task 4: Scheda *Ideogram 4.6* di Model Converter (APP)

**Files:**
- Create: `Sources/FiboCore/Ideogram46Conversion.swift`, `Sources/FiboConverter/Ideogram46View.swift`, `Tests/FiboCoreTests/Ideogram46ConversionTests.swift`
- Create: `Third-party/0033…0035-*.patch` (`git format-patch a5e388d..ideogram-4-6` in ENGINE, numerate dopo la 0032)
- Modify: `Sources/FiboConverter/ContentView.swift`, `Scripts/build-app.sh` (versione `1.7`), `README.md`, `NOTICE.md` (trentacinque patch)

**Interfaces:**
- Consumes: `ModelConverter --ideogram-4-6`, `QuantI8x -i <f16> -m ideogram_4 -o <i8x>`, `Safetensors.merge`, `CustomJSON.register`, `Pipeline.removeModelFile`, `WorkStep`, `RequiredFile`, `Precision`.
- Produces: `Ideogram46Job(shard1:shard2:models:work:helpers:precision:)`; `Ideogram46Conversion` con `shard1`, `shard2`, `modelBase = "ideogram_4_6_dev"`, `model(_:)`, `locate(in:) -> [RequiredFile: URL]`, `missingDependencies(in:) -> [String]`, `customJSONEntry(file:) -> [String: Any]`, `steps(_:) -> [WorkStep]`.

- [ ] **Step 1: test che falliscono**, sul modello di `KandinskySRConversionTests` (strumenti finti che accettano solo le opzioni vere)
  - `testSourcesAreTheTwoTransformerShards`: nomi, dimensioni e URL come nei vincoli.
  - `testCustomJSONEntry`: `version "ideogram_4"`, `text_encoder`, `autoencoder`, `prefix ""`, `upcast_attention false`, `default_scale 16`, `objective u 1000`, `noise_discretization rf`, nessun `modifier`; la `note` contiene "12 steps", "guidance 1", "Shift 1", "DDIM Trailing"; il nome della i8x finisce in "(8-bit S)".
  - `testLocateAcceptsBrowserRenamedFiles`: file sparsi (`FileHandle.truncate` alla dimensione esatta) di nome `…-00001-of-00002 (1).safetensors` e `…-00002-of-00002-1.safetensors` → trovati; un file dello stesso nome ma con la dimensione di Fibo → ignorato.
  - `testMissingDependencies`: cartella vuota → i due nomi, text encoder poi VAE; con entrambi presenti → `[]`.
  - `testStepsMergeConvertQuantizeAndRegister`: con `.eightBitS`, resta `ideogram_4_6_dev_i8x.ckpt`, `custom.json` ha la voce, il file unito in `work` è stato rimosso.
- [ ] **Step 2:** `swift test --filter Ideogram46ConversionTests` → non compila.
- [ ] **Step 3: implementare `Ideogram46Conversion`.** Passi: unione dei due file in `work` → `--ideogram-4-6` in `work` (cancellando prima un'eventuale uscita: la conversione ripresa riparte da un ckpt nuovo) → rimozione del file unito → quantizzazione → eventuale f16 nella cartella modelli (dati prima del `.ckpt`, come Kandinsky) → registrazione. `locate` accetta il nome esatto o con suffisso ` (n)` / `-n` prima dell'estensione, e sempre la dimensione esatta.
- [ ] **Step 4:** `swift test` → tutto PASS.
- [ ] **Step 5: vista**, sul modello di `KandinskySRView`: licenza (testo con le condizioni commerciali, link a pagina e `model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL`, spunta), due righe di download, avviso per ogni dipendenza mancante (dice di scaricare Ideogram 4 nell'app per averla), scelta del risultato (i8x circa 9,5 GB consigliato, f16 circa 18,6 GB), avviso che il modello gira solo sul server di DT Hub e che l'editing arriverà. Spazio richiesto: 57 GB con i8x, 50 GB solo f16 (file unito 18,6 + f16 18,6 + i8x 9,5, con margine). Cartella di lavoro `_ideogram46-work`.
- [ ] **Step 6:** aggiornare README (scheda nuova, nona), NOTICE, `Third-party/`; `Scripts/build-app.sh` → "Built build/Model Converter.app". Aprire l'app, controllare la scheda con uno screenshot.
- [ ] **Step 7:** commit `Ideogram 4.6 tab (1.7)`.

### Task 5: Server e prova sui pesi veri

**Files:**
- Modify (SERVER): i file toccati dai task 1-3
- Modify (HUB, ramo nuovo `ideogram-4-6`): `Server/krea2-edit.patch`, `Server/README.md`

**Serve dall'utente:** i due file del transformer in Downloads (e, per il confronto, `vae/diffusion_pytorch_model.safetensors`, 168 MB). Se mancano, fare gli step 1-2 e fermarsi dicendolo.

- [ ] **Step 1:** salvare `git diff f4d03b02` di SERVER nello scratchpad **e** in `$HUB/build/server-src/backup-pre-ideogram46.patch`. Applicare le patch 0033-0035 con `git apply --3way` (`--exclude` per `Apps/ModelConverter/*` se non si applicano: il server non lo usa).
- [ ] **Step 2:** `swift build -c release --product gRPCServerCLI` → riesce.
- [ ] **Step 3: convertire** con la scheda (o gli stessi comandi) nella cartella modelli dell'utente, `/Volumes/LLM-VLM/Models`. Atteso: `ideogram_4_6_dev_i8x.ckpt` di circa 9,5 GB e la voce in `custom.json`.
- [ ] **Step 4: VAE.** `ModelConverter --flux2-vae` sul VAE di Ideogram, in una cartella dello scratchpad; confrontare i tensori con `flux_2_vae_f16.ckpt` (uguali entro l'arrotondamento FP16). Se differiscono, fermarsi e dirlo.
- [ ] **Step 5: generare** con `draw-things-cli` di ENGINE (opzioni da `--help`), cartella modelli di prova nello scratchpad con collegamenti ai file veri e un proprio `custom.json`: 1024×1024 e 2048×2048, 12 passi, guidance 1, Shift 1, DDIM Trailing, prompt con testo da scrivere. Guardare le immagini. Un'immagine di rumore o a colori falsati si indaga con la skill systematic-debugging (primi sospetti: segno dell'uscita, ordine delle statistiche, curva).
- [ ] **Step 6: controlli del Review Focus.** Stesso seed con Resolution Dependent Shift spento e acceso → immagini identiche. Ideogram 4 Fast, stesso seed, prima (binario precedente) e dopo: mostrare le due immagini all'utente (cambia il VAE).
- [ ] **Step 7:** copiare il binario precedente accanto come `gRPCServerCLI-macOS.pre-ideogram46`, sostituire quello in `$HUB/build/server-src/Custom-gRPCServerCLI` (con le `*.bundle`), rigenerare `Server/krea2-edit.patch` (`git diff f4d03b02` senza `Package.resolved`), verificarla con `git apply --check` su un worktree pulito di `f4d03b02`, aggiornare `Server/README.md`.
- [ ] **Step 8:** commit in HUB `Server: Ideogram 4.6 (text to image)`. La prova dentro DT Hub (Update nella scheda Modelli) la fa o la autorizza l'utente: richiede di puntare l'app al server nuovo.
