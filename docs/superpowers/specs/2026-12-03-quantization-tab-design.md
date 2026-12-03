# Scheda "Quantizzazione" in Model Converter

## Scopo
Vedere i modelli presenti nella cartella dei modelli, riconoscere quelli non quantizzati e
quantizzarli nel formato scelto, senza dover indicare a mano la famiglia.

## Obiettivi
- Elenco dei modelli di diffusione: voci di `custom.json` e file ufficiali riconosciuti dal catalogo del motore.
- Quelli non quantizzati (f16/bf16) sono evidenziati e quantizzabili.
- Scelta del formato: i8x, q8p, q6p.
- L'originale non viene mai modificato.

## Fuori ambito
- Ricomprimere file già quantizzati.
- Encoder, VAE, LoRA, ControlNet, upscaler.
- i4x: rimandato finché la variante esatta non è verificata su un file ufficiale.
- Confronto automatico della qualità.

## Approcci considerati
- **A (scelto):** formato a scelta, con l'elenco dei pesi da non toccare definito per famiglia. Flessibile; ogni coppia va provata.
- **B:** solo le ricette dei file ufficiali. Più sicuro, poca scelta.
- **Scartato:** una regola unica per tutti. Può degradare le immagini senza errori.

## La scheda
- Riga: nome, famiglia, dimensione (file + `-tensordata`), stato, menu formato, pulsante Quantizza.
- Stati: non quantizzato (evidenziato); quantizzato (con i codec trovati); famiglia non supportata (con il motivo); file mancante.
- Lo stato si legge dai codec dei tensori (`Store.codec(for:)`), non dal nome del file.
  Basta un tensore in q4p–q8p o i8x per considerare il file quantizzato; ezm7/fpzip/zip sono senza perdita.
- La famiglia viene da `custom.json` (`version`), altrimenti dal catalogo (`ModelZoo`).
- Una quantizzazione alla volta, con registro e annullamento come nelle altre schede (`WorkRunner`).

## Formati
Le esclusioni di ogni famiglia (FP16, FP32, solo ezm7) restano quelle attuali di `QuantI8x`.
Il formato scelto vale per le matrici comprimibili:

| Scelta | Matrici principali | `ada_ln` e convoluzioni |
|---|---|---|
| i8x | i8x | i8x |
| q8p | q8p | q8p |
| q6p | q6p | q8p |

- "Verificato": le coppie già provate (i8x per Fibo 2.0, Ming-Image, Kandinsky ImageSR). Tutte le altre sono marcate "sperimentale".
- Kandinsky ImageSR: solo i8x. H3 Image: le AdaLN grandi restano q8p anche con i8x, come nei file di Draw Things.
- LTX, LongCat, H3 video: non supportati.
- Senza l'opzione formato, `QuantI8x` si comporta come oggi, così le altre schede non cambiano.

## Risultato
- File `<base>_<formato>.ckpt` (il suffisso `_f16`/`_bf16` viene sostituito). Se esiste già, si chiede conferma.
- Nuova voce in `custom.json`: copia di quella originale (o della specifica di catalogo), con `file` nuovo e
  `name` "<nome> (<formato>)". Backup di `custom.json` come oggi.
- Scrittura su file temporaneo; rinomina e registrazione solo se il numero di tensori in uscita è uguale a quello
  in ingresso. In caso di errore o annullamento il temporaneo viene eliminato.
- `QuantI8x` termina con errore se un tensore non si legge (oggi lo salta in silenzio).
- Prima di partire si controlla lo spazio libero (almeno la dimensione dell'originale).

## Lasciato a chi implementa
- Come l'app interroga il catalogo e i codec: proposta, un sottocomando di elenco in `QuantI8x` con uscita JSON,
  perché l'app non collega le librerie del motore.
- Le modifiche al motore vanno in un nuovo patch sul ramo `fork-vae`; va aggiornato anche il default di `FORK`
  in `Scripts/build-app.sh`, che punta ancora a `fork-ming-layer`.

## Verifica
- Test: stato e famiglia di ogni riga, nomi dei file, voce `custom.json`, controllo dei tensori.
- Prova reale: un modello f16 locale nei tre formati, generazione a parità di seed in Draw Things / DT Hub.
