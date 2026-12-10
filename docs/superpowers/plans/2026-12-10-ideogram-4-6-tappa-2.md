# Ideogram 4.6, tappa 2 (editing e snapback): piano di implementazione

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ideogram 4.6 modifica immagini (tela e Moodboard) nel server di DT Hub, e DT Hub rimette i pixel non modificati, con un interruttore.

**Architecture:** Il grafo del DiT non cambia. I riferimenti diventano token da 512 valori, passano nel proiettore `__ref_proj__` dentro l'encoder fisso e si accodano al contesto testuale; la tabella delle posizioni si allunga allo stesso modo. Lo snapback è una funzione pura in HubCore, applicata al risultato prima del salvataggio.

**Tech Stack:** Swift 6, s4nnc (motore), SwiftUI/CoreGraphics/Accelerate (DT Hub), SwiftPM + XCTest / Swift Testing come nei file vicini.

**Spec:** `docs/superpowers/specs/2026-12-10-ideogram-4-6-design.md` (sezioni «Tappa 2» e «Tappa 2: snapback»).

**Percorsi:** APP = `/Users/existenz/Software developement/Fibo Converter`; HUB = `/Users/existenz/Software developement/DT Hub`; ENGINE = `$HUB/Developer-krea2/fork-vae`; SERVER = `$HUB/Developer-krea2/fork-dth`; SP = scratchpad della sessione.

**Rami:** ENGINE resta su `ideogram-4-6`; SERVER su `dthub-server`; APP crea `ideogram-4-6-editing` da `main`; HUB crea `ideogram-editing` **da `ideogram-magic-prompt`** (non ancora unito: così l'app di prova ha entrambe le cose).

## Global Constraints

- Riferimenti: tela (se c'è), poi Moodboard attivo in ordine. Proporzioni mantenute, lati multipli di 32, area non oltre l'uscita, al massimo 20480 token in tutto.
- VAE: solo la media; normalizzazione dei latenti; token di 4×4 latenti, 512 valori in ordine riga, colonna, canale.
- Sequenza: immagine in uscita, testo, riferimenti. Con riferimenti il prompt non ha il turno finale dell'assistente.
- Senza riferimenti il risultato è identico a quello di oggi (stesso seed, stessa immagine). Ideogram 4.0 non cambia.
- Snapback: soglia 15, sfocatura σ 8, sfumatura 60, curva `a²(3 − 2a)`, allineamento colore in LAB sull'anello se ha più di 50 pixel. Interruttore «Ripristina i pixel non modificati», acceso di serie e ricordato. TIFF a virgola mobile invariato.
- Niente push, release o modifiche a `/Applications` senza l'OK dell'utente. Si fermano solo i programmi avviati da noi.
- Commit con `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. `.serena/` non si aggiunge.

## Review Focus

1. Moodboard molto più grande dell'uscita, o tanti riferimenti: ridotti entro i limiti, nessun crash (Task 1, test sulle dimensioni).
2. Riferimento minuscolo o molto stretto (lato sotto 32): il lato diventa 32, nessun crash (Task 1).
3. Guidance sopra 1 con riferimenti (il modello nasce senza): l'immagine esce, nessun crash (Task 1 sulle lunghezze, Task 4 prova vera con `--cfg 3`).
4. Tela con margini da riempire o con maschera: lo snapback non rimette il colore di riempimento (Task 5).
5. Risultato di dimensioni diverse dal riferimento (hires fix, upscaler): resta com'è (Task 5).

---

### Task 1: ENGINE, le funzioni dei riferimenti

**Files:**
- Create: `Libraries/SwiftDiffusion/Sources/Ideogram4_6References.swift`
- Modify: `Libraries/SwiftDiffusion/Sources/Models/Ideogram4.swift` (`Ideogram4RotaryPositionEmbedding`)
- Test: `Libraries/SwiftDiffusion/Tests/Ideogram46Tests.swift`

**Interfaces (Produces, tutte `public`):**
- `Ideogram4ReferenceSizes(_ sources: [(height: Int, width: Int)], outputHeight: Int, outputWidth: Int) -> [(height: Int, width: Int)]` (pixel)
- `Ideogram4ReferenceTokens<T>(_ latent: DynamicGraph.Tensor<T>) -> DynamicGraph.Tensor<T>`: `[1, h, w, 32]` → `[1, (h/4)*(w/4), 512]`
- `Ideogram4Prompt(_ text: String, references: Int) -> String`
- `Ideogram4ReferenceLength(contextLength: Int, tokenLengthUncond: Int, tokenLengthCond: Int, isCfgEnabled: Bool) -> Int`
- `Ideogram4RotaryPositionEmbedding(textLength:gridHeight:gridWidth:referenceGrids: [(height: Int, width: Int)] = [], of:)`; righe: immagine, testo, riferimenti.

Regole non ricavabili dai test:
- Dimensioni: `scala = min(1, sqrt(pixelUscita / pixelSorgente))`, ogni lato `max(32, floor(lato·scala/32)·32)`. Se i token `Σ (h/32)(w/32)` superano 20480, si moltiplicano tutte le scale per `sqrt(20480 / totale)` e si ripete.
- Posizioni dei riferimenti: base del primo = `textLength`; base del successivo = base + `max(gh, gw)` + 1 del precedente. Il token (riga r, colonna c) ha `(t, h, w) = (base, base + r, base + c)`. Per `k < 60`: `k % 3 == 1` usa h, `== 2` usa w, il resto t (come per l'immagine).

- [ ] **Step 1: test che falliscono**, in `Ideogram46Tests`:
  - `testReferenceSizesKeepAnOnGridCanvas`: `[(1024,1024)]`, uscita 1024×1024 → `[(1024,1024)]`.
  - `testReferenceSizesShrinkToTheOutputArea`: `[(3000,2000)]`, uscita 1024×1024 → `[(1248,832)]`.
  - `testReferenceSizesNeverGoBelowOneToken`: `[(20,4000)]` → entrambi i lati multipli di 32 e ≥ 32.
  - `testReferenceSizesStayWithinTheTokenBudget`: otto `(2048,2048)`, uscita 2048×2048 → somma token ≤ 20480, tutte uguali.
  - `testReferenceTokensPackRowColumnChannel`: latente `[1,4,8,32]` con valore `y*10000 + x*100 + c`; token 1, indice `(riga 2, colonna 3, canale 5)` = `2*128 + 3*32 + 5` → valore `20000 + 700 + 5`.
  - `testPromptDropsTheAssistantTurnWithReferences`: 0 → `"<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n"`; 2 → `"<|im_start|>user\nx<|im_end|>\n"`.
  - `testReferenceLength`: `(130, 0, 100, false)` → 30; `(260, 100, 100, true)` → 30; `(100, 0, 100, false)` → 0.
  - `testReferencePositions`: `textLength 10`, griglia immagine 2×2, riferimenti `[(2,3), (4,2)]`: la tabella ha 4 + 10 + 6 + 8 righe; per il primo token del secondo riferimento e per l'ultimo, le colonne k=0,1,2 sono cos/sin di `p / 5_000_000^(2k/256)` con `(14,14,14)` e `(14,17,15)`. Senza `referenceGrids` la tabella è uguale a quella di oggi.
- [ ] **Step 2:** `swift test --filter Ideogram46Tests` → non compila.
- [ ] **Step 3:** implementare.
- [ ] **Step 4:** stesso comando → PASS.
- [ ] **Step 5:** commit `Ideogram 4.6: reference sizes, tokens and positions`.

### Task 2: ENGINE, collegare i riferimenti alla generazione

**Files:**
- Modify: `Libraries/LocalImageGenerator/Sources/LocalImageGenerator.swift` (`tokenize` caso `.ideogram4`, i quattro punti che chiamano `tokenize`, `encodeImageCond`)
- Modify: `Libraries/SwiftDiffusion/Sources/UNetFixedEncoder.swift` (caso `.ideogram4`)
- Modify: `Libraries/SwiftDiffusion/Sources/Models/UNetProtocol.swift` (caso `.ideogram4` di compilazione e di esecuzione)

**Interfaces:** Consumes: Task 1 e `Ideogram4HasReferenceProjector`, `Ideogram4ReferenceProjector()`.

- [ ] **Step 1: prompt.** Caso `.ideogram4` di `tokenize`: `references = modifier == .kontext || .kontextKv ? images : 0`; usa `Ideogram4Prompt`; con riferimenti il testo negativo è quello positivo (così la guidance non ha effetto e le lunghezze coincidono). Per `.ideogram4` i chiamanti contano in `images` solo gli shuffle con peso > 0.
- [ ] **Step 2: codifica.** In `encodeImageCond`, `.ideogram4` esce dal gruppo che restituisce `(nil, [])`: solo con modificatore kontext, sorgenti = tela poi shuffle con peso > 0; ridimensionate con `Ideogram4ReferenceSizes` (filtro a scatola per i fattori ≥ 2 e poi bilineare, come il ramo Krea 2, senza ritaglio); `firstStage.encode`, primi 32 canali, `firstStage.scale`. Restituisce `(nil, [latenti])`.
- [ ] **Step 3: encoder fisso.** Se `referenceImages` non è vuoto e il file ha il proiettore: token con `Ideogram4ReferenceTokens`, concatenati, ripetuti per `batchSize`; modello `Ideogram4ReferenceProjector()` letto da `"__ref_proj__"` (stessi codec del `dit`); il risultato si accoda a `fixedConditions[0]` (con CFG: dopo la parte negativa **e** dopo la positiva); `referenceGrids` (latente/4) va nella tabella delle posizioni.
- [ ] **Step 4: sampler.** Nei due casi `.ideogram4` di `UNetProtocol`, `r = Ideogram4ReferenceLength(contextLength: textShape[1], …)` si aggiunge a `tokenLengthUncond` e `tokenLengthCond` prima di tagliare il testo. Con `r = 0` il percorso è quello di oggi.
- [ ] **Step 5:** `swift test --filter Ideogram46Tests` → PASS; `swift build -c release --product draw-things-cli` → riesce.
- [ ] **Step 6:** commit `Ideogram 4.6: image editing with reference latents`.

### Task 3: APP, il modello è di editing

**Files:**
- Modify: `Sources/FiboCore/Ideogram46Conversion.swift` (`customJSONEntry`), `Sources/FiboConverter/Ideogram46View.swift:107`
- Test: `Tests/FiboCoreTests/Ideogram46ConversionTests.swift:103`

- [ ] **Step 1:** creare il ramo e committare spec e piano. Nel test, `XCTAssertNil(entry["modifier"])` diventa `XCTAssertEqual(entry["modifier"] as? String, "kontext")`.
- [ ] **Step 2:** `swift test --filter Ideogram46ConversionTests` → FAIL.
- [ ] **Step 3:** aggiungere `"modifier": "kontext"`; il testo della vista diventa «Ideogram 4.6 runs only on the server of DT Hub. It makes images from text and edits them: the canvas and the Moodboard pictures are the references.»
- [ ] **Step 4:** `swift test` → PASS.
- [ ] **Step 5:** la voce già installata: copiare `/Volumes/LLM-VLM/Models/custom.json` in `custom.json.bak-ideogram-editing`, aggiungere `"modifier": "kontext"` alla sola voce `ideogram_4_6_dev_i8x.ckpt`; `diff` → una sola riga aggiunta (il formato del file resta).
- [ ] **Step 6:** commit `Ideogram 4.6 is an editing model`.

### Task 4: SERVER e verifiche vere

**Files:** `$HUB/Server/krea2-edit.patch`, `$HUB/Server/README.md`, `$HUB/build/server-src/Custom-gRPCServerCLI`; test numerico in `Ideogram46Tests.swift`.

- [ ] **Step 1: confronto dei token col codice ufficiale.** In un venv nello scratchpad: `torch`, `numpy`, `pillow`, `safetensors`, `opencv-python-headless` da PyPI (autorizzati con l'approvazione del piano). I sorgenti `ideogram4` di GitHub in una cartella a parte; Python con `-I`. Stessa PNG 512×384, VAE già scaricato: `_encode_reference_image` ufficiale contro un test del motore attivo solo con `IDEOGRAM46_REFERENCE_PNG` e `IDEOGRAM46_VAE`, che scrive i token in Float32. Expected: forma `192×512`, differenza massima < 0,02. Se non torna: superpowers:systematic-debugging, non si prosegue.
- [ ] **Step 2: server.** Come nel Task 7 del piano della tappa 1: salvare il diff di SERVER, portare i due commit del motore con `git apply --3way`, `swift build -c release --product gRPCServerCLI`, conservare il binario attuale come `gRPCServerCLI-macOS.pre-editing`, sostituirlo, rigenerare `krea2-edit.patch` e verificarla con `git apply --check` su un worktree pulito di `f4d03b02`, aggiornare il README (Ideogram 4.6: editing).
- [ ] **Step 3: prove vere** con `SP/servergen.sh` (server avviato e fermato dallo script, porta 7897), modello 4.6, 12 passi, guidance 1, Shift 1, DDIM Trailing, seed 42:
  - da testo, binario vecchio e nuovo: pixel identici;
  - tela + «cambia il colore di …»: la modifica c'è e il resto si riconosce;
  - due immagini (`--image` due volte) + una richiesta che cita «image 1» e «image 2»: entrambe usate;
  - tela con `--cfg 3`: l'immagine esce;
  - Ideogram 4.0: pixel identici tra vecchio e nuovo.
  Guardare ogni immagine. Annotare tempo e memoria con uno e due riferimenti.
- [ ] **Step 4:** commit su HUB (ramo `ideogram-editing`): `Server: Ideogram 4.6 image editing`; commit su SERVER.

### Task 5: DT Hub, la funzione snapback

**Files:**
- Create: `Packages/Sources/HubCore/Control/Snapback.swift`
- Test: `Packages/Tests/HubCoreTests/SnapbackTests.swift`

**Interfaces (Produces):**
```swift
public enum Snapback {
  /// `mask`: come `GenerationInputs.mask` (trasparente = rigenerato). Nil se le dimensioni di `reference` non sono quelle di `output`.
  public static func apply(
    output: CGImage, reference: CGImage, mask: CGImage? = nil, changeThreshold: Float = 15,
    blurSigma: Float = 8, feather: Float = 60, shadeMatch: Bool = true) -> CGImage?
}
```
Algoritmo (da `snapback.py`): `d` = media sui canali di `|uscita − riferimento|`, sfocata con σ; `core = d ≥ soglia`, più le zone trasparenti della maschera; `a = clip(1 − dist/feather, 0, 1)` con la distanza euclidea da `core`, poi `a²(3 − 2a)`; anello = `0 < dist ≤ feather`; se `shadeMatch` e l'anello ha più di 50 pixel, a ogni canale LAB dell'uscita si somma la differenza delle medie (riferimento − uscita) sull'anello; risultato = `rif·(1 − a) + uscita·a`. Pixel in sRGB 8 bit; sfocatura separabile con Accelerate.

- [ ] **Step 1: test che falliscono** (immagini costruite nel test, rumore con seed fisso):
  - `restoresUntouchedPixelsExactly`: uscita = riferimento + 3 livelli ovunque e un quadrato 64–128 a 250: l'angolo da 200 in poi è identico al riferimento, il centro del quadrato ha media > 200.
  - `identicalOutputIsTheReference`.
  - `maskedAreaSurvivesWithoutChange`: riferimento nero, uscita bianca, maschera trasparente nel quadrato 0–16, soglia 1e9, feather 0, senza allineamento: bianco dentro, nero fuori.
  - `flatFillUnderTheMaskIsNotRestored`: riferimento grigio, uscita uguale tranne +5 nella metà destra, maschera trasparente a destra: la metà destra resta quella dell'uscita.
  - `otherSizeGivesNil`: riferimento 300×200, uscita 256×256.
- [ ] **Step 2:** `cd Packages && swift test --filter SnapbackTests` → non compila.
- [ ] **Step 3:** implementare.
- [ ] **Step 4:** stesso comando → PASS.
- [ ] **Step 5: confronto con l'ufficiale** sulla coppia tela/risultato del Task 4 (un test attivo solo con `DTHUB_SNAPBACK_PAIR=<cartella>` scrive il PNG; `diff_snapback` ufficiale nel venv): differenza media < 1 livello, pixel che differiscono di oltre 8 livelli < 0,5%. Annotare il tempo a 1024×1024 e 2048×2048 in release; oltre 3 s a 2048 va detto nel resoconto.
- [ ] **Step 6:** commit `Snapback: restore the pixels an edit did not change`.

### Task 6: DT Hub, interruttore, RUN e Migliora prompt

**Files:**
- Create: `Packages/Sources/HubCore/Generation/SnapbackStep.swift`
- Modify: `HubCore/Generation/GenerationSession.swift` (`start`, `save`), `HubCore/PromptAssist/PromptAssistant.swift`, `App/Generation/GenerationController.swift` (le due chiamate a `session.start`, `enhancePrompt`), `App/Generation/Cards/InputCard.swift`, `App/Localizable.xcstrings`, `README.md`
- Test: `Packages/Tests/HubCoreTests/SnapbackStepTests.swift`, `PromptAssistantMagicTests.swift`

**Interfaces:**
```swift
public enum SnapbackStep {
  public static func make(enabled: Bool, family: String?, editModel: Bool, inputs: GenerationInputs)
    -> (@Sendable (CGImage) -> CGImage)?
}
// GenerationSession.start(..., intermediate: URL? = nil, finish: (@Sendable (CGImage) -> CGImage)? = nil)
// PromptAssistant.enhance(_:family:images:canvas:editsImages: Bool = false)
```
- `make` dà nil se spento, famiglia diversa da `ideogram_4`, modello non di editing o nessuna immagine. Riferimento: `inputs.image` (con `inputs.mask`); senza tela, il primo hint con peso > 0. Se `Snapback.apply` dà nil, l'immagine resta com'è.
- `finish` si applica solo ai risultati immagine, prima del salvataggio, fuori dal main actor; non alle passate `intermediate`, ai video e ai TIFF.
- `editModel` ed `editsImages` = `selectedModel()?.capabilities.isEditModel == true` (per la passata di una pipeline, quello del suo modello).
- Interruttore: `UserDefaults` chiave `ideogram.snapback`, default `true`; in `InputCard`, visibile solo con famiglia `ideogram_4` e modello di editing. Chiavi `card.input.snapback` («Ripristina i pixel non modificati» / «Restore unchanged pixels») e `card.input.snapback.help` («Dopo una modifica rimette i pixel che il modello non ha cambiato. Spegnilo per cambi leggeri su tutta l'immagine.» / «After an edit, puts back the pixels the model did not change. Turn it off for subtle changes to the whole picture.»).
- **Migliora prompt:** il magic prompt da testo non si usa quando `editsImages` e ci sono immagini (trasformerebbe una richiesta di modifica in una scena nuova): si segue il percorso normale, che manda le immagini all'LLM. Aggiorna la riga corrispondente del progetto `2026-12-10-magic-prompt-ideogram-design.md`.

- [ ] **Step 1: test che falliscono:** `SnapbackStepTests` (i quattro casi nil; tela: un risultato identico salvo un quadrato torna con l'angolo uguale alla tela; solo Moodboard della stessa misura: idem; misura diversa: immagine invariata). `GenerationSession`: con un backend finto e un `finish` che dà un'immagine nota, il file salvato è quella; con `intermediate` il `finish` non è chiamato. Magic: `editingWithPicturesSkipsTheMagicPrompt` (adattatore mai chiamato, `respond` chiamato con le immagini) e `editingWithoutPicturesKeepsTheMagicPrompt`.
- [ ] **Step 2:** `swift test --filter "Snapback|GenerationSession|PromptAssistant"` → non compila.
- [ ] **Step 3:** implementare.
- [ ] **Step 4:** stesso comando → PASS; `xcodebuild -project ../DTHub.xcodeproj -scheme DTHub -destination 'platform=macOS' build` → `BUILD SUCCEEDED`.
- [ ] **Step 5:** commit `Ideogram 4.6 editing: restore unchanged pixels, with a switch`.

### Task 7: Verifica finale e app di prova

- [ ] **Step 1:** `swift test --skip "QueueRunnerTests|PluginRegistrySessionTests"` e poi quelle due da sole → PASS (hanno tempi stretti e falliscono sotto carico anche su `main`).
- [ ] **Step 2:** build Release in `build/edit` e pacchetto come nel Task 5 del piano del magic prompt, copia in `$HUB/build/edit/try/DT Hub.app` con il server nuovo; `codesign --verify --deep --strict` → senza errori. `/Applications` non si tocca.
- [ ] **Step 3:** resoconto: cosa provare (editing con tela, con due immagini, interruttore acceso e spento, Migliora prompt), tempi misurati, cosa non è stato verificato.
