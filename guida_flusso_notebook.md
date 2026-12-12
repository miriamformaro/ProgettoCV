# Guida al Flusso di Lavoro dei Notebook del Progetto

Questo documento descrive in dettaglio il funzionamento logico e operativo dei quattro notebook che compongono il progetto di **Stima della Posa 2D Multi-Persona**, concentrandosi esclusivamente sul **flusso di lavoro**, sulle decisioni metodologiche e sul passaggio delle informazioni da una fase all'altra.

---

## Visione d'Insieme della Pipeline

Il progetto è organizzato in **quattro tappe sequenziali**, ciascuna affidata a un notebook dedicato:

```mermaid
flowchart TD
    A["Notebook 1<br/>Esplorazione del Dataset, Controllo Qualità<br/>e Suddivisione per Video"] --> B["Notebook 2<br/>Primo Stadio: Rilevazione delle Persone<br/>(Confronto Modello Generico vs Specializzato)"]
    A --> C["Notebook 3<br/>Secondo Stadio: Stima delle 16 Articolazioni<br/>(Confronto Architetture e Criteri di Errore)"]
    B --> D["Notebook 4<br/>Pipeline Completa sul Test Set,<br/>Verifica Ufficiale e Analisi per l'Esame"]
    C --> D
```

All'avvio di ciascun notebook nell'ambiente cloud, il sistema sincronizza automaticamente i materiali leggeri del progetto (struttura di lavoro e cataloghi delle annotazioni) dall'archivio remoto personale, collegandoli alla raccolta separata delle fotografie caricata sulla piattaforma di calcolo. In tutto il percorso, **le immagini di test restano completamente isolate** fino all'ultimo notebook.

---

## Notebook 1 — Analisi Esplorativa, Controllo Qualità e Suddivisione dei Dati

### Scopo del Notebook
Comprendere la natura dei dati forniti, verificare che le annotazioni geometriche coincidano perfettamente con il contenuto visivo delle fotografie e costruire una separazione rigorosa tra l'insieme di addestramento e quello di validazione interna.

### Flusso di Lavoro
1. **Censimento iniziale dei dati**: il notebook esamina l'archivio delle annotazioni di partenza per quantificare il volume complessivo di lavoro: numero totale di fotografie uniche, numero complessivo di persone etichettate e numero di filmati originali da cui sono stati estratti i fotogrammi.
2. **Studio dell'affollamento delle scene**: viene analizzato quante persone annotate compaiono in ciascuna immagine (una, due o tre), così da conoscere la distribuzione tra scene singole e scene multi-persona con possibili sovrapposizioni tra corpi.
3. **Analisi della visibilità delle articolazioni**: per l'intero insieme delle sedici articolazioni corporee viene calcolata la ripartizione tra:
   - articolazioni chiaramente visibili nell'inquadratura;
   - articolazioni appartenenti alla persona ma nascoste dietro oggetti o altri individui (occluse);
   - articolazioni prive di annotazione (ad esempio perché tagliate fuori dai bordi della fotografia).
   Questa analisi guida il trattamento successivo dei dati: nulla viene scartato, i punti visibili e quelli occlusi vengono mantenuti come obiettivi da imparare, mentre i punti non annotati vengono contrassegnati per essere ignorati durante il calcolo dell'errore.
4. **Suddivisione anti-contaminazione per video di origine**: l'insieme di partenza viene diviso in un gruppo di **addestramento (85%)** e un gruppo di **validazione (15%)** imponendo un vincolo fondamentale: tutti i fotogrammi provenienti dallo stesso video vengono assegnati in blocco allo stesso gruppo. Ciò evita che immagini quasi identiche (fotogrammi consecutivi della stessa scena) compaiano sia in addestramento sia in validazione, garantendo che i punteggi ottenuti in validazione riflettano una reale capacità di generalizzazione su scene mai viste.
5. **Creazione del riferimento ufficiale di validazione**: i dati del gruppo di validazione vengono riorganizzati ed esportati nella stessa identica struttura usata dalla docente per la verifica finale, permettendo di simulare l'esame in modo fedele durante tutte le fasi intermedie.
6. **Verifica visiva di allineamento**: su un campione casuale di fotografie vengono disegnati i riquadri delle persone e l'intero scheletro corporeo (dopo aver riallineato l'origine delle coordinate). Questo controllo visivo certifica che le articolazioni cadano esattamente sui punti anatomici giusti e che l'ordine dei sedici punti e le connessioni tra arti destri e sinistri siano corretti.

---

## Notebook 2 — Primo Stadio: Rilevazione delle Persone

### Scopo del Notebook
Sviluppare e valutare il primo anello della catena: un modulo capace di esaminare un'intera fotografia, individuare ogni persona presente racchiudendola in un riquadro e assegnare un grado di certezza a ciascuna rilevazione, con l'obiettivo di superare ampiamente la soglia obbligatoria di sbarramento dell'80% di persone trovate.

### Flusso di Lavoro
1. **Recupero delle partizioni di lavoro**: il notebook carica la suddivisione tra addestramento e validazione creata nella tappa precedente (o la rigenera seguendo la stessa regola deterministica per video, se la sessione cloud è nuova).
2. **Valutazione del modello di riferimento pre-addestrato**: prima di qualunque modifica, un rilevatore già istruito su un vastissimo catalogo fotografico generico viene messo alla prova sulle immagini di validazione cercando unicamente la figura umana. Le sue rilevazioni vengono filtrate e abbinate ai riquadri reali secondo le regole ufficiali del progetto per stabilire il punteggio di partenza.
3. **Preparazione rapida dell'archivio per l'addestramento**: le immagini dei soli gruppi di addestramento e validazione vengono collegate senza duplicare file pesanti su disco; per ciascuna fotografia vengono lette rapidamente solo le dimensioni esterne (larghezza e altezza) in modo da esprimere la posizione e la grandezza dei riquadri delle persone in proporzione alle dimensioni dell'immagine.
4. **Specializzazione del rilevatore sul dataset del progetto**: il modello viene addestrato per quindici cicli completi (epoche) sulle immagini del progetto. Nelle prime fasi il sistema osserva composizioni artificiali di più immagini per abituarsi a persone di scale molto diverse; nelle ultime dieci fasi questa composizione viene disattivata per permettere al rilevatore di rifinire con estrema precisione i bordi dei riquadri su fotogrammi naturali. Al termine di ogni ciclo viene controllata la qualità sulle immagini di validazione.
5. **Confronto finale e archiviazione del rilevatore**: concluso l'addestramento, la versione migliore ottenuta viene rivalutata con la metrica ufficiale d'esame e confrontata con il modello generico iniziale. Questo confronto mette in luce un fenomeno chiave del dataset: poiché in molte fotografie compaiono comparse sullo sfondo prive di annotazione, il modello generico tende a trovare quasi la totalità delle persone presenti (massimizzando la quota di soggetti annotati catturati), mentre il modello specializzato impara a ricalcare con altissima precisione i contorni dei soggetti principali, diventando però più selettivo sui soggetti secondari. Il modello addestrato viene infine salvato per la fase conclusiva.

---

## Notebook 3 — Secondo Stadio: Stima della Posa Corporea

### Scopo del Notebook
Addestrare, monitorare e confrontare i modelli incaricati di ricostruire lo scheletro di ciascuna persona (le sedici articolazioni), sperimentando sia la differenza tra un'architettura semplice e una avanzata, sia l'impatto di diversi criteri di calcolo dell'errore e di diverse tecniche di estrazione delle coordinate finali.

### Flusso di Lavoro
1. **Impostazione dell'esperimento**: all'inizio del flusso si sceglie quale combinazione mettere alla prova nella sessione:
   - *Architettura*: una rete classica che prima comprime l'immagine e poi la espande gradualmente (modello semplice di riferimento) oppure una rete che mantiene un flusso ad alta risoluzione lungo tutta l'elaborazione fondendo dettagli fini e visione d'insieme del corpo (modello avanzato principale).
   - *Criterio di apprendimento*: una penalizzazione standard che pesa allo stesso modo tutte le articolazioni annotate, oppure una penalizzazione mirata che ad ogni passo individua e pesa maggiormente le otto articolazioni su cui il modello sta commettendo l'errore più grande (tipicamente polsi, caviglie o punti nascosti).
2. **Isolamento della singola persona e arricchimento visivo**: per ogni individuo presente nei dati di addestramento, la fotografia originale viene ritagliata attorno al suo riquadro aggiungendo un margine di sicurezza (per evitare che mani o piedi vicini ai bordi vengano esclusi) e portata a una dimensione uniforme. Durante l'addestramento, ad ogni passaggio l'immagine ritagliata viene modificata in modo casuale:
   - ribaltamento orizzontale a specchio, accompagnato dallo scambio automatico delle etichette tra parte destra e parte sinistra del corpo;
   - ingrandimenti o rimpicciolimenti casuali e rotazioni inclinate;
   - leggere variazioni di luminosità e contrasto.
   Questo arricchimento impedisce la memorizzazione meccanica delle foto e insegna al modello a riconoscere le articolazioni in qualunque postura o condizione di luce.
3. **Generazione delle mappe di calore obiettivo**: per ciascuna delle sedici articolazioni viene costruita una piccola mappa bidimensionale che presenta una macchia di intensità massima esattamente nel punto in cui si trova l'articolazione e valore nullo altrove. Se un'articolazione non era stata annotata all'origine, la sua mappa viene disattivata affinché il modello non venga né premiato né punito su di essa.
4. **Addestramento distribuito e verifica ad ogni epoca**: il modello elabora i dati sfruttando in parallelo le risorse grafiche disponibili e riducendo progressivamente l'ampiezza degli aggiornamenti man mano che si avvicina alla convergenza. Alla fine di ogni epoca viene eseguita una prova completa sull'insieme di validazione: per ogni persona il modello viene interrogato sia sul ritaglio normale sia su quello specchiato, le due mappe risultanti vengono mediate, i picchi vengono convertiti in coordinate sulla fotografia originale e viene calcolato il punteggio ufficiale di accuratezza normalizzato sulla dimensione della testa.
5. **Salvataggio continuo anti-interruzione**: ogni volta che il punteggio di validazione supera il record precedente, il sistema mette al sicuro una copia dedicata del miglior modello raggiunto fino a quel momento. Contemporaneamente, al termine di ogni epoca aggiorna anche un file di salvataggio completo dello stato di lavoro, che consente di ripartire esattamente dall'ultima epoca conclusa qualora la sessione cloud dovesse interrompersi per limiti di tempo.
6. **Bilancio sperimentale e studio del raffinamento spaziale**: a fine addestramento vengono generati i grafici dell'andamento dell'errore e dell'accuratezza rispetto alle due soglie d'esame. Infine, sul miglior modello salvato vengono messe a confronto tre modalità di lettura delle mappe di calore (lettura grezza del singolo punto massimo, correzione fine sub-pixel basata sui valori adiacenti al picco, e combinazione tra correzione sub-pixel e doppia lettura specchiata), quantificando il guadagno concreto portato da ciascun accorgimento.

---

## Notebook 4 — Test End-to-End, Generazione della Consegna e Analisi Finale

### Scopo del Notebook
Rappresenta il flusso di collaudo e produzione finale da consegnare: collega in sequenza i due stadi per processare da zero tutte le immagini inedite del set di test, genera e certifica il file ufficiale delle previsioni e produce le analisi quantitative e qualitative per la presentazione orale.

### Flusso di Lavoro
1. **Caricamento dei due moduli specializzati**: il notebook recupera i pesi definitivi del rilevatore di persone (dal primo stadio) e dello stimatore di posa migliore (dal secondo stadio), mettendoli in modalità di sola valutazione.
2. **Esecuzione in cascata sull'intero set di test**: ciascuna delle 4.464 fotografie di test attraversa automaticamente l'intera pipeline senza usare alcuna informazione esterna:
   - *Passaggio 1 (Dove sono le persone)*: la fotografia completa entra nel rilevatore, che restituisce l'elenco dei riquadri individuati e il relativo punteggio di confidenza. Se in un fotogramma non viene rilevata alcuna persona, viene registrata una voce vuota per preservare la completezza del catalogo.
   - *Passaggio 2 (Ritaglio multiplo)*: tutti i riquadri trovati nella fotografia vengono allargati con il margine protettivo, ritagliati e portati al formato standard richiesto dallo stimatore di posa.
   - *Passaggio 3 (Ricostruzione degli scheletri)*: i ritagli di tutte le persone della scena vengono analizzati simultaneamente dallo stimatore di posa (con doppia osservazione normale/specchiata e localizzazione sub-pixel dei sedici picchi).
   - *Passaggio 4 (Riproiezione sulla foto originale)*: le sedici posizioni trovate su ciascun ritaglio vengono trasformate a ritroso per riportarle esattamente alle coordinate e alle proporzioni della fotografia di partenza, ordinando i soggetti dal più sicuro al meno sicuro.
3. **Esportazione e collaudo formale del file di consegna**: tutte le previsioni vengono raccolte nel file finale nominato con il numero di matricola. Prima di procedere, un controllo automatico ispeziona l'intero archivio verificando che siano presenti tutte le 4.464 fotografie richieste, che i nomi dei campi rispettino alla lettera le specifiche del valutatore della docente, che ogni persona possieda esattamente sedici coppie di coordinate valide e che non vi siano valori mancanti o corrotti.
4. **Calcolo delle metriche ufficiali d'esame**: il file generato viene sottoposto allo stesso identico protocollo di valutazione della docente: filtro delle rilevazioni sotto soglia, abbinamento ottimale uno-a-uno tra persone previste e persone reali, verifica del superamento dello sbarramento sulla rilevazione e calcolo della media pesata finale sulla precisione delle articolazioni rispetto alle due soglie di punteggio.
5. **Analisi degli errori per articolazione e tavole qualitative**: nell'ultima fase il risultato globale viene scomposto articolazione per articolazione in un grafico riassuntivo, utile per discutere all'orale quali parti del corpo vengono localizzate con maggiore facilità (come capo, collo e spalle) e quali rappresentano le sfide principali (come polsi e caviglie, soggetti a movimenti ampi e frequenti occlusioni). Infine vengono generate tavole visive che affiancano, sulle stesse immagini di test, gli scheletri reali di riferimento e gli scheletri ricostruiti dalla pipeline, pronte per illustrare punti di forza e casi limite durante la presentazione finale.
