# Guida all'Orale — Multi-Person 2D Pose Estimation (Computer Vision)

**Studenti:** Miriam Formaro (276604) · Nicola Mercuri (276966)  
**Pipeline Finale:** `YOLO12m Pretrained (COCO)` + `ViTPose-Base (16 kp MPII)` + `MaskedOHKMLoss` + `Flip TTA (+0.75)` + `DARK` + `Pose-NMS`  
**Metriche Finali:** `Val Recall@0.5 = 0.9948`, `Val PCKh@0.1 = 0.4012` (Oracle `0.4030`) | `Test Recall@0.5 = 0.9947 (5.776/5.807)`, `Test PCKh@0.1 = 0.4001` (> Baseline 2 Bonus `0.38`)

---

## 1. Domande su Dataset, Split e Regole Critiche

### D1. Perché lo split Train/Validation è stato fatto per `vidx` e cosa succede se `vidx` è mancante?
**Risposta:** I fotogrammi del sottocampione MPII provengono da video YouTube: frame consecutivi dello stesso video condividono sfondo, illuminazione, abiti e soggetti quasi identici. Uno split casuale per immagine causerebbe **data leakage** (il modello memorizzerebbe il video e otterrebbe metriche di validazione falsamente alte). Usando `GroupShuffleSplit(test_size=0.15, random_state=42)` raggruppato per `vidx` (con `assert` di intersezione vuota su video e immagini), tutti i frame di uno stesso video finiscono interamente in Train (`1.603` video, `8.895` img, `11.707` istanze) o in Validation (`284` video, `1.643` img, `2.106` istanze). In [src/split_data.py](src/split_data.py), se `vidx` fosse `NaN`, il raggruppamento ricade automaticamente su `image_name`.

### D2. Come avete gestito la conversione `1-based → 0-based` e i punti `visibility = 0` vs `-1`?
**Risposta:**
* **Coordinate:** in MPII le annotazioni dei keypoint provengono da Matlab (`1-based`), mentre le bbox fornite dalla traccia sono già `0-based`. In [src/dataset.py](src/dataset.py) sottraiamo sistematicamente `1.0` ai soli keypoint annotati (`visibility >= 0` e non `NaN`), così le predizioni del modello nascono nativamente `0-based` e si allineano a `GT_INDEX_MATLAB=True, PRED_INDEX_MATLAB=False` di [evaluation.ipynb](evaluation.ipynb).
* **Visibilità:** sull'intero `train.pkl` (`221.008` annotazioni = `13.813 × 16`), il **72.9%** dei giunti è visibile (`1`), il **20.9%** è occluso ma annotato (`0`) e il **6.2%** è non annotato (`-1/NaN`, soprattutto caviglie/ginocchia fuori inquadratura). Non eliminiamo le righe con `-1` (perderemmo gran parte del dataset): imputiamo `-1.0` e impostiamo `target_weight = 0.0` (anche per i punti che escono dal crop dopo augmentation) così da escluderli dalla loss. I punti `0` (occlusi ma annotati) partecipano invece al training con peso `1.0`, esattamente come vengono valutati da `evaluation.ipynb` (`valid = visibility >= 0`).

---

## 2. Domande sulle Scelte Architetturali (Letteratura e Confronti)

### D3. Perché avete scelto una pipeline Top-Down a due stadi invece di un modello One-Stage / Bottom-Up?
**Risposta:** Tre motivi concreti, confermati sperimentalmente:
1. **Precisione sub-pixel su `PCKh@0.1`:** sul Test Set la tolleranza mediana di `PCKh@0.1` è di appena **7.54 px** sull'immagine intera (**2.93 px** nel crop `192×256`). Un modello One-Stage (come `YOLO26m-pose`, da noi testato) predice tutti gli scheletri in un solo passaggio sull'intera immagine e si è fermato a `PCKh@0.1 = 0.2420` (sotto Baseline 1 `0.34`). Nel Top-Down, ogni persona — anche molto lontana, come il 3° sciatore di `087146059.jpg` — viene ritagliata e portata alla piena risoluzione `192×256` con aspect ratio `3:4` costante (`pad = 1.25×`).
2. **Costo computazionale contenuto:** il dataset contiene al massimo 3 persone annotate per fotogramma (il 74.5% delle immagini ne ha solo 1), quindi il costo lineare nel numero di persone tipico del Top-Down resta molto ridotto.
3. **Allineamento diretto al protocollo di valutazione:** lo Stage 1 può essere ottimizzato per massimizzare `Recall@0.5` e lo Stage 2 per massimizzare `PCKh@0.1`.

### D4. Perché Heatmap 2D invece di Regressione diretta delle coordinate `(x, y)`?
**Risposta:** La regressione diretta tramite layer fully-connected collassa la geometria spaziale 2D in un singolo vettore, è più incline all'overfitting su dataset medi e non fornisce una distribuzione di probabilità spaziale. Le **16 heatmap gaussiane `48×64` (stride 4, `σ = 2.0`)**:
1. preservano l'equivalenza spaziale 2D;
2. offrono una **confidenza esplicita per singolo giunto** (il valore di picco della heatmap), che sfruttiamo attivamente sia nel **filtro anti-falsi positivi** (`top6_pose_conf ≥ 0.30`) sia nella **Pose-NMS** (`conf ≥ 0.25`);
3. consentono la decodifica continua sub-pixel **DARK** al 2° ordine.

### D5. Come funziona internamente `ViTPose-Base-Simple` e perché supera CNN come `HRNet-W32`?
**Risposta:**
* **Architettura interna (`~85.9M` parametri, Xu et al., NeurIPS 2022):** il crop RGB `256×192` viene suddiviso in patch `16×16` (`16×12 = 192` token), elaborati da **12 blocchi Transformer Encoder** (`embed_dim = 768`, 12 attention head). Il suffisso `-simple` indica un decoder leggero: upsampling bilineare `×4` (da `16×12` a `64×48`, stride 4) + `ReLU` + singola convoluzione `Conv2d(768 → 16, kernel=3×3, padding=1)`.
* **Perché batte `HRNet-W32`:** abbiamo testato anche `HRNet-W32` pre-addestrato su ImageNet (40 epoche): ha raggiunto `0.2997` con argmax e `0.3350` con sub-pixel (appena sotto Baseline 1). `ViTPose-Base` beneficia sia della **self-attention globale** (che cattura dipendenze a lungo raggio tra testa, busto e arti occlusi) sia del **pre-training specifico su ~150k pose umane di MS COCO** (anziché sola classificazione ImageNet).

### D6. Come avete adattato i 17 keypoint COCO ai 16 keypoint MPII? Perché il warm-start anatomico è così efficace?
**Risposta:** MS COCO ha **17 keypoint** (`5` punti del volto: naso, 2 occhi, 2 orecchie + `12` arti) e **non possiede** `Pelvis`, `Thorax`, `Upper Neck` né `Head Top`. In [src/models.py](src/models.py) sostituiamo `head.conv` (`768 → 17` diventa `768 → 16`) mantenendo l'ordine rigido MPII `0..15`:
* **12 arti condivisi** (`0–5` e `10–15`): copia esatta dei pesi e bias dai canali COCO corrispondenti;
* **4 giunti centrali MPII**: media anatomica dei filtri vicini — `Pelvis (6)` da Anche COCO `[11, 12]`, `Thorax (7)` e `Upper Neck (8)` da Spalle COCO `[5, 6]`, `Head Top (9)` da Occhi COCO `[1, 2]`.
Senza alcun passo di gradient descent (**Epoca 0**), il modello parte già da **`Val PCKh@0.1 = 0.2776`** e supera la Baseline Bonus (`0.3834`) già alla **1ª epoca**.

---

## 3. Domande su Stage 1 (Detector) e Post-Processing

### D7. Come mai `YOLO12m Pretrained (COCO)` (`0.9877`) batte nettamente il `Fine-Tuned su MPII` (`0.9117`)? Non avreste dovuto addestrare anche il detector?
**Risposta:** Abbiamo eseguito realmente il fine-tuning di `YOLO12m` per 15 epoche sulle `11.707` bbox del Train Set (`8.895` img, `640 px`, `batch 16`), e poi confrontato entrambi in modo imparziale sul Validation Set (`conf = 0.50`):
* **Causa del calo del Fine-Tuned (`−7.60 pp`):** MPII annota al massimo 3 persone per fotogramma; spettatori o passanti reali sullo sfondo **non hanno bbox GT**. Durante il fine-tuning YOLO viene penalizzato come falso positivo ogni volta che rileva queste persone reali, diventando eccessivamente cauto: alza la Precision (`0.910`, `mAP50 = 0.961`) ma perde sensibilità e fa scendere la Recall sotto soglia `0.50`.
* **Vantaggio di MS COCO:** `YOLO12m` pre-addestrato ha visto `>118k` immagini e `>260k` persone annotate esaustivamente, generalizzando meglio sui soggetti parziali o piccoli. La selezione automatica salvata in `pipeline_config.json` sceglie quindi il Pretrained, coerentemente con il protocollo orientato alla Recall.

### D8. Non state "aggirando" la soglia `score >= 0.5` di `evaluation.ipynb` rimappando gli score in `[0.50, 1.00]` e abbassando `det_conf` a `0.30`?
**Risposta:** No, e i numeri lo dimostrano chiaramente:
1. Se avessimo semplicemente abbassato la soglia a `0.30` senza filtri avremmo inondato il JSON di falsi positivi di sfondo.
2. Invece usiamo **ViTPose come verificatore umano di secondo stadio**: un box con confidenza YOLO compresa tra `0.30` e `0.55` viene **scartato** a meno che ViTPose non trovi almeno 6 giunti chiari (`media top-6 ≥ 0.30`), e poi **Pose-NMS** rimuove sia i duplicati sullo stesso scheletro (`IoU > 0.55` e distanza media dei giunti affidabili `< 6%` della diagonale) sia i frammenti d'arto (`containment > 0.80`, `area_ratio < 0.45`, `score < 0.55`).
3. Sul Test Set otteniamo `10.362` predizioni su `4.464` immagini = **2.32 persone/immagine** (a fronte di `1.30` annotate, quindi in media appena ~1 persona reale non annotata sullo sfondo per foto). La trasformazione monotona `0.50 + 0.50 · s` preserva esattamente l'ordinamento di confidenza e segnala che la detection ha superato la doppia validazione Stage 1 + Stage 2.

### D9. Spiegate matematicamente il bug geometrico di `Flip TTA` (`+0.75` celle) e la decodifica `DARK`.
**Risposta:**
* **Flip TTA (`+0.75` celle = `3 px`):** con crop largo `W_in = 192` (`0..191`) e heatmap larga `W_hm = 48` (`0..47`, `stride = 4`), un keypoint a `x = 40` cade nella heatmap dritta a `40 / 4 = 10.00`. Sull'immagine ribaltata si trova a `x' = 191 − 40 = 151`, cioè in heatmap a `151 / 4 = 37.75`. Quando ribaltiamo indietro il tensore heatmap (`47 − u'`), il picco finisce a `47 − 37.75 = 9.25` — spostato a sinistra di esattamente `(stride − 1) / stride = 0.75` celle (**3 pixel** nel crop!). Poiché la tolleranza mediana di `PCKh@0.1` nel crop è solo **2.93 px**, mediare la heatmap dritta e quella ribaltata senza traslare quest'ultima di `+0.75` celle tramite `F.grid_sample` distruggerebbe la precisione.
* **DARK (Zhang et al., CVPR 2020):** dopo uno smoothing gaussiano `11×11 (σ = 2.0)` che modula la heatmap attorno al massimo `(px, py)`, si passa al logaritmo sulla patch `3×3` attorno al picco (il logaritmo di una gaussiana è un paraboloide quadratico esatto!). Si stimano gradiente $\nabla$ e matrice Hessiana $H$ per differenze finite e si trova il vertice analitico $\Delta = -H^{-1}\nabla$ (con clipping in `[-0.75, +0.75]` e fallback al segno del gradiente se $H$ non è definita negativa). Questo elimina la quantizzazione di `4 px/cella`, valendo circa **`+3.5` punti percentuali** di `PCKh@0.1` rispetto all'argmax (come già verificato su HRNet: `0.2997 → 0.3350`).

---

## 4. Domande su Loss, Curve di Apprendimento e Risultati

### D10. Perché `MaskedOHKMLoss` (50% MSE + 50% OHKM Top-8) invece della sola MSE standard? Cosa succede nei mezzi busti con meno di 8 giunti annotati?
**Risposta:** La MSE standard (anche mascherata) pesa in modo identico articolazioni facili e quasi sempre visibili (collo, testa, spalle) e articolazioni difficili/occluse (polsi, caviglie, anche), diluendo il gradiente sui casi critici. Inspirandoci a CPN (Chen et al., CVPR 2018), combiniamo `50%` MSE globale (che garantisce stabilità dell'intero scheletro) e `50%` **Online Hard Keypoint Mining** sui `K = 8` giunti (metà scheletro) a errore più alto per persona.  
In [src/losses.py](src/losses.py), **se una persona ha meno di 8 giunti annotati** (es. un mezzo busto), i giunti mancanti hanno `masked_mse = 0` e `target_weight = 0`: anche entrando nei `topk`, contribuiscono `0` al numeratore e `0` al denominatore (`topk_weights.sum().clamp(min=1.0)`), mantenendo la media esatta e non distorta.

### D11. Nel grafico della Loss (Slide 10) la Train Loss scende fino a `0.00074` mentre la Val Loss risale leggermente dopo l'epoca 9 (`0.00129 → 0.00134`): è overfitting? Come fa la Val PCKh@0.1 a salire fino all'epoca 16?
**Risposta:** È una dinamica tipica del training su heatmap gaussiane:
1. Sì, dopo l'epoca ~9–10 inizia un **lieve overfitting sull'ampiezza/forma pixel-per-pixel delle heatmap** sul training set (soprattutto per giunti ambigui o occlusi, dove il modello diventa leggermente più "sicuro" del necessario e la MSE lo penalizza).
2. Tuttavia **la MSE misura l'errore quadratico di intensità su tutti i `48×64 = 3.072` pixel**, mentre **la `PCKh@0.1` dipende solo dalla coordinata del picco massimo (DARK)**. Tra l'epoca 10 e l'epoca 16 i picchi continuano a localizzarsi con maggiore precisione sub-pixel portando la `Val PCKh@0.1` al massimo di **`0.4030`** (Oracle) / **`0.4012`** (End-to-End). Selezionando e congelando il best checkpoint proprio sul picco di Validation PCKh (Epoca 16), evitiamo il degrado delle epoche 17–20 e otteniamo una generalizzazione eccellente sul Test (`0.4001`, scarto di appena `-0.0011`).

### D12. Perché `Left Hip (0.1946)` e `Right Hip (0.1846)` vanno così peggio di polsi (`0.44–0.45`) e gomiti (`0.47`)?
**Risposta:** In benchmark standard (`PCKh@0.5`), polsi e caviglie sono i più difficili; ma a **`PCKh@0.1`** (raggio mediano di soli `2.93 px` nel crop!) lo scenario si inverte per tre cause congiunte:
1. **Massimo tasso di occlusione tra i 14 giunti valutati:** su `test_gt.json`, `Right/Left Hip` sono occlusi nel **25.8%–28.5%** dei casi (e `Pelvis` nel **43.9%**), contro lo `0.0%` di `Upper Neck` e `Head Top`.
2. **Assenza di contorni visivi netti:** gomiti, polsi e testa hanno bordi anatomici ad alto contrasto; le anche sono invece nascoste sotto pantaloni, giacche o gonne, quindi anche l'incertezza intrinseca di annotazione umana supera spesso `0.1 × head_size`.
3. **Domain shift COCO → MPII:** la definizione anatomica del punto *hip* in COCO (su cui ViTPose è pre-addestrato) differisce leggermente dalla convenzione MPII; con un `lr_backbone = 1e-4` conservativo, il modello preserva in parte il prior COCO sui fianchi.

### D13. Cosa rappresentano le 31 persone perse dal detector sul Test Set (`5.776 / 5.807`, Recall `0.9947`)?
**Risposta:** Solo lo **0.53%** delle istanze GT viene mancato dal detector (`31` persone su `5.807`), tipicamente casi estremi di occlusione quasi totale (solo una parte di testa/busto visibile), forte sovrapposizione in folla o soggetti minuscoli a bassissimo contrasto sullo sfondo. Lo scarto minimo tra Validation (`0.9948`) e Test (`0.9947`) conferma la stabilità dello Stage 1.

### D14. Come migliorereste ulteriormente il sistema con più risorse o tempo?
**Risposta:**
1. **Risoluzione più alta dei crop:** passare da `192×256` (heatmap `48×64`) a `288×384` (heatmap `72×96`), riducendo l'errore di griglia del 33% (a parità di stride 4) — utile soprattutto per `PCKh@0.1`.
2. **Decoder Classic Deconv o SimCC:** provare `vitpose-base` con decoder `ConvTranspose2d` appreso oppure rappresentazione 1D separata `SimCC` (Li et al., ECCV 2022) per localizzazione sub-pixel diretta.
3. **Mitigazione dei casi limite osservati:** aggiungere rotazioni fino a `±90°` (per alpinisti/ginnasti orizzontali come `022879817.jpg`), **Random Erasing / Cutout** (per simulare zaini e occlusioni sul tronco), **Motion Blur sintetico** (per casi come `043194502.jpg`), e un fine-tuning leggermente più lungo o con `UDP` (*Unbiased Data Processing*) per ridurre lo shift residuo sulle anche.
