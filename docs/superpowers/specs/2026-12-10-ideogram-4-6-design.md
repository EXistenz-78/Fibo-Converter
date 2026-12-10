# Ideogram 4.6 (dev) in Model Converter e DT Hub

## Intento
Usare in locale [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) con DT Hub, sia da testo sia per
l'editing con immagini di riferimento, che è la novità principale della 4.6.

## Obiettivi
- Tappa 1: testo → immagine, 12 passi, guidance 1, con la curva dei passi di Ideogram.
- Tappa 2: editing con la tela e le immagini del Moodboard.
- Conversione da una scheda di Model Converter, a partire dai file che l'utente scarica da sé.

## Non obiettivi
- Magic prompt per l'editing (prompt `image_to_image`, il Qwen che guarda i riferimenti): si progetta dopo la
  tappa 2. Quello da testo è fatto, con un progetto a parte in DT Hub.
- Verifica delle didascalie JSON.
- Maschere.
- Pesi fp8 / nf4, addestramento di LoRA, compatibilità delle LoRA di Ideogram 4 (non provata).
- Funzionare nel server ufficiale di Draw Things: il riferimento è il server di DT Hub.
- Pubblicare release: serve un via libera a parte.

Sarebbe un fallimento anche un modello che genera immagini plausibili ma con colori o dettaglio peggiori
dell'originale, o una modifica che cambia il comportamento di Ideogram 4 oltre alla correzione descritta sotto.

## Vincoli
- Licenza dei pesi: non commerciale; uso commerciale solo sotto 1 milione di dollari di ricavi annui. L'app non
  contiene né scarica pesi; le copie convertite non si condividono.
- Le modifiche al motore sono patch del fork, elencate in `Third-party/` e `NOTICE.md` come le altre.

## Approcci considerati
1. **Solo testo → immagine, come un Ideogram 4.** Poco lavoro, ma curva dei passi approssimata e niente editing.
2. **Completo, in due tappe** (scelto dall'utente). La tappa 1 si verifica con immagini vere prima di toccare l'editing.

## Cosa si è verificato (10/12/2026)
- `transformer/config.json`: 34 strati, 18 teste da 256, MLP 12288, adaLN 512, 128 canali, testo 53248
  (13 × 4096), `ref_in_channels` 512. Stesse dimensioni del grafo `Ideogram4` del motore.
- Indice dei pesi: 529 tensori, nomi diffusers (`attention.to_q` …) che il mappatore del motore già conosce. In più
  rispetto a Ideogram 4: `ref_latent_proj.{weight,bias}` e `reference_latent_indicator.weight`.
- Due file, 18,56 GB in BF16.
- Text encoder Qwen3-VL-8B-Instruct, strati 0,3,…,33,35: gli stessi di `encodeIdeogram4`. Non vede le immagini.
- VAE `AutoencoderKLFlux2`, 32 canali; statistiche dei latenti uguali a quelle di Ideogram 4.
- Nella cartella modelli dell'utente ci sono già `qwen_3_vl_8b_instruct_q8p.ckpt` e `flux_2_vae_f16.ckpt`.

## Come si fa

### Versione del modello
Resta `ideogram_4`. Il motore riconosce la 4.6 dalla presenza nel file del proiettore dei riferimenti (come già fa
per il DiT incondizionato di Ideogram 4). Una versione nuova richiederebbe di toccare decine di `switch` senza
vantaggi.

### Indicatori dei token
Il codice ufficiale somma `reference_latent_indicator[0]` a testo e immagine in uscita. La conversione lo assorbe:
- `indicator[i] = embed_image_indicator[i] + reference_latent_indicator[0]` per i = 0 (testo), 1 (uscita);
- `bias del proiettore dei riferimenti = ref_latent_proj.bias + embed_image_indicator[0] + reference_latent_indicator[1]`.

Così il grafo di testo → immagine resta quello di Ideogram 4 e per l'editing serve un solo strato in più.

### Campionamento
Per `i` da `N` a `0`, con `u = i / N`:

    sigma_i = expit(mu + 2.25 · ndtri(u))        mu = 1.25 + 0.25 · ln(larghezza · altezza / 512²)

Il primo valore vale 1 e l'ultimo 0 (l'originale li limita con logSNR in [-15, 18]: stessi limiti). È una griglia di
sigma per numero di passi e risoluzione, nello stile di `RFSigmaGridDiscretization`; lo Shift si applica sopra,
quindi **Shift 1 = curva originale**. Vale solo per i file 4.6.

### Correzione delle statistiche del VAE
Il motore ufficiale (commit `fb309a61`, 9/12/2026) ha riordinato per canale le statistiche dei latenti di
`ideogram4`; il fork ha ancora l'ordine vecchio. Si riporta quella modifica. **Cambia anche i risultati di
Ideogram 4 / 4 Fast** già installati: va detto nelle note e confrontato con un'immagine prima e dopo.

### Model Converter
Scheda *Ideogram 4.6*: riconosce i due file per nome e dimensione, converte (unendoli), quantizza a 8-bit S con la
regola di `ideogram4`, e registra la voce in `custom.json` con `version: ideogram_4`,
`text_encoder: qwen_3_vl_8b_instruct_q8p.ckpt`, `autoencoder: flux_2_vae_f16.ckpt`, flusso rettificato, e nelle note
12 passi, guidance 1, Shift 1. Se text encoder o VAE mancano, la scheda lo dice e indica dove trovarli. Risultato:
circa 9,5 GB (8-bit S) o 18,6 GB (f16).

### DT Hub
Server ricostruito con le patch. L'app importa la voce con *Update* nella scheda Modelli; non si prevedono modifiche
all'app nella tappa 1.

### Tappa 2: editing
- La voce prende `modifier: kontext` (DT Hub lo riconosce già come modello di editing).
- Riferimenti: la tela, se c'è, poi le immagini del Moodboard, nell'ordine ("image 1", "image 2" nel prompt).
- Ogni riferimento conserva le sue proporzioni; i lati sono multipli di 32 e l'area non supera quella dell'uscita
  (scelta di chi scrive: l'originale accetta fino a 4096² per riferimento, troppo per la memoria). Al massimo
  20480 token in tutto.
- VAE (solo la media), normalizzazione dei latenti, token da 4×4 latenti (512 valori: riga, colonna, canale).
- Sequenza: immagine in uscita, testo, riferimenti. Posizioni dei riferimenti come in `_reference_position_ids`,
  a partire dalla lunghezza del testo.
- Con riferimenti il prompt non ha il turno finale dell'assistente.
- La voce già installata in `custom.json` va aggiornata con `modifier: kontext`, senza riconvertire (con copia di
  riserva). Le conversioni nuove la scrivono già così.

### Tappa 2: snapback (aggiunto il 10/12/2026)
Il modello rigenera tutti i pixel: anche le zone non citate cambiano un poco, e la deriva si somma quando un
risultato diventa la sorgente del successivo. Lo snapback rimette i pixel non modificati.

Approcci considerati:

| Approccio | Pro e contro | Esito |
|---|---|---|
| **A. In DT Hub, automatico, con interruttore** | nessuna modifica al server; vale in modalità incrementale; solo in DT Hub | **scelto dall'utente** |
| B. Nel server | vale con qualsiasi programma; per spegnerlo serve un'impostazione nuova nel server | scartato |
| C. Pulsante sul risultato | non tocca nulla senza che si veda; va premuto ogni volta | scartato |

- **Interruttore** «Ripristina i pixel non modificati», nella scheda Generazione, acceso di serie e ricordato.
  Si vede solo con un modello di editing della famiglia `ideogram_4`.
- **Riferimento:** la tela così come viene inviata (già alle dimensioni dell'uscita); senza tela, la prima immagine
  del Moodboard, solo se ha le stesse dimensioni in pixel del risultato. Altrimenti non si fa nulla.
- **Calcolo**, come `snapback.py` ufficiale: differenza media dei canali, sfocatura gaussiana σ 8; è cambiato ciò
  che arriva a 15; sfumatura di 60 pixel attorno (curva `a²(3 − 2a)`); prima della fusione, colore dell'uscita
  allineato al riferimento in LAB sull'anello attorno alla zona cambiata (se ha più di 50 pixel).
- Vale per ogni risultato: RUN singolo, coda, serie, modalità incrementale, richieste via MCP.

Decisioni di chi scrive:
- Si salva solo l'immagine ripristinata; per avere quella grezza si spegne l'interruttore e si rigenera con lo
  stesso seed.
- Un cambiamento leggero su tutta l'immagine può essere annullato in parte: è il limite dichiarato anche da
  Ideogram, e il motivo dell'interruttore.
- L'eventuale TIFF a virgola mobile resta come lo produce il modello.

## Verifiche
- La curva dei passi: test contro i valori calcolati con la formula ufficiale.
- Conversione: test della scheda con strumenti finti, come le altre; conteggio dei tensori sul file vero.
- VAE: confronto fra `vae/diffusion_pytorch_model.safetensors` di Ideogram e `flux_2_vae_f16.ckpt`.
- Qualità: immagini vere a 1024 e 2048 con testo da scrivere, confrontate con quelle degli esempi ufficiali.
- Editing: confronto numerico dell'ingresso dei riferimenti (token e posizioni) con il codice ufficiale, poi prove
  vere con uno e due riferimenti.
- Se un confronto con PyTorch sul modello intero non sta in memoria, lo si fa su un solo strato.
- Snapback: i casi dei test ufficiali (pixel non toccati identici al riferimento, uscita identica restituita
  identica, interruttore spento) e un confronto con la funzione ufficiale su una coppia di immagini vere. Se per il
  confronto serve installare OpenCV in un ambiente temporaneo, si chiede prima.

## Rischi
- Il segno e la scala dell'uscita si presumono uguali a Ideogram 4: lo dice solo la prima immagine vera.
- Il server ufficiale di Draw Things, leggendo lo stesso `custom.json`, mostrerebbe il modello ma lo userebbe con la
  curva sbagliata.

## Lasciato a chi realizza
Nomi dei file convertiti, come il convertitore riceve i due file, da quale albero del fork si costruisce il server,
testi dell'interfaccia.
