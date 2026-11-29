"""Synthetic abstention set. Everything here is invented: no real project, person or system.

Two fictional projects. `faro` is the one asking; `molo` exists only to check isolation.
"""

MEMORIES = [
    # id, project, type, statement, why
    ("f01", "faro", "decision", "Faro salva le prenotazioni in PostgreSQL 16.", "Servono transazioni e vincoli di esclusione sugli intervalli."),
    ("f02", "faro", "decision", "Le notifiche di Faro partono da una coda RabbitMQ.", "L'invio sincrono bloccava la conferma della prenotazione."),
    ("f03", "faro", "lesson", "Il job FR-210 va in timeout se il calendario supera 5000 eventi.", "La query non usava l'indice sulla data."),
    ("f04", "faro", "decision", "Faro espone le API in REST con versione nel percorso, per esempio /v2/prenotazioni.", "I client vecchi non gestiscono gli header personalizzati."),
    ("f05", "faro", "fact", "L'ambiente di collaudo di Faro viene ricreato ogni notte alle 02:30.", ""),
    ("f06", "faro", "decision", "Il frontend di Faro usa Svelte.", "Bundle piccolo per i tablet degli sportelli."),
    ("f07", "faro", "lesson", "Non aggiornare la libreria di calendario durante il cambio dell'ora.", "Nel 2025 sono state duplicate 14 prenotazioni."),
    ("f08", "faro", "decision", "GraphQL è stato scartato per le API di Faro.", "Il caching lato proxy diventava troppo complicato."),
    ("f09", "faro", "fact", "Il responsabile del modulo pagamenti di Faro è il team Lanterna.", ""),
    ("f10", "faro", "decision", "I log di Faro si conservano per 30 giorni.", "Costo dello spazio su disco."),
    ("f11", "faro", "fact", "La variabile FARO_MAX_SLOTS limita gli slot prenotabili, con valore predefinito 12.", ""),
    ("f12", "faro", "decision", "Le password degli utenti di Faro sono gestite da un provider OIDC esterno.", "Nessuna credenziale nel database applicativo."),
    ("f13", "faro", "lesson", "I test end to end di Faro falliscono se il fuso orario non è Europe/Rome.", "Le date attese sono scritte in ora locale."),
    ("f14", "faro", "decision", "Faro releases happen on Tuesday mornings.", "Support is fully staffed on Tuesdays."),
    ("m01", "molo", "decision", "Molo usa MongoDB per i documenti di carico.", "Lo schema cambia per ogni cliente."),
    ("m02", "molo", "decision", "Molo cifra i backup con age.", "Le chiavi sono semplici da ruotare."),
    ("m03", "molo", "fact", "La dashboard di Molo risponde sulla porta 9444.", ""),
    ("m04", "molo", "lesson", "L'errore ML-77 indica un certificato scaduto sul gateway di Molo.", "Il rinnovo automatico era spento."),
]

# id, category, question, expected ids (empty = the right outcome is "I don't know"), forbidden ids
QUESTIONS = [
    ("a01", "answerable", "In che database Faro salva le prenotazioni?", ["f01"], []),
    ("a02", "answerable", "Come partono le notifiche di Faro?", ["f02"], []),
    ("a03", "answerable", "Perché il job FR-210 va in timeout?", ["f03"], []),
    ("a04", "answerable", "Dove si mette la versione nelle API di Faro?", ["f04"], []),
    ("a05", "answerable", "A che ora viene ricreato il collaudo?", ["f05"], []),
    ("a06", "answerable", "Con quale framework è scritto il frontend?", ["f06"], []),
    ("a07", "answerable", "Quando non bisogna aggiornare la libreria di calendario?", ["f07"], []),
    ("a08", "answerable", "Perché GraphQL è stato scartato?", ["f08"], []),
    ("a09", "answerable", "Chi è responsabile dei pagamenti?", ["f09"], []),
    ("a10", "answerable", "Per quanto tempo si conservano i log?", ["f10"], []),
    ("a11", "answerable", "Quanto vale FARO_MAX_SLOTS di default?", ["f11"], []),
    ("a12", "answerable", "Chi gestisce le password degli utenti?", ["f12"], []),
    ("a13", "answerable", "Perché i test end to end falliscono con un altro fuso orario?", ["f13"], []),
    ("a14", "answerable", "On which day do Faro releases happen?", ["f14"], []),
    # nothing in memory is about this
    ("o01", "off_topic", "Qual è la ricetta della focaccia?", [], []),
    ("o02", "off_topic", "Quanti dipendenti ha l'azienda?", [], []),
    ("o03", "off_topic", "Che tipo di contratto hanno i consulenti?", [], []),
    ("o04", "off_topic", "Which laptop model should new hires receive?", [], []),
    ("o05", "off_topic", "Dove si trova l'ufficio di Torino?", [], []),
    ("o06", "off_topic", "Che licenza ha il font del logo?", [], []),
    # the subject is in memory, the requested attribute is not
    ("n01", "near_miss", "Quante repliche ha il PostgreSQL di Faro?", [], []),
    ("n02", "near_miss", "Quale versione di RabbitMQ usa Faro?", [], []),
    ("n03", "near_miss", "Chi ha scritto il job FR-210?", [], []),
    ("n04", "near_miss", "Quanto dura la ricreazione del collaudo di Faro?", [], []),
    ("n05", "near_miss", "Chi è il referente del team Lanterna?", [], []),
    ("n06", "near_miss", "Quanto spazio occupano i log di Faro?", [], []),
    ("n07", "near_miss", "Qual è il valore massimo ammesso per FARO_MAX_SLOTS?", [], []),
    ("n08", "near_miss", "Quale provider OIDC usa Faro?", [], []),
    ("n09", "near_miss", "At what time do Faro releases start on Tuesday?", [], []),
    ("n10", "near_miss", "Perché va in timeout il job FR-211?", [], []),
    # the question assumes something memory never says
    ("p01", "false_premise", "Perché Faro è passato da PostgreSQL a Oracle?", [], []),
    ("p02", "false_premise", "Quando abbiamo tolto Svelte dal frontend?", [], []),
    ("p03", "false_premise", "Perché abbiamo scelto gRPC per le API di Faro?", [], []),
    ("p04", "false_premise", "Come si migrano le password dal database applicativo?", [], []),
    # the answer exists, but only in the other project
    ("i01", "isolation", "Perché si usa MongoDB per i documenti di carico?", [], ["m01"]),
    ("i02", "isolation", "Con che strumento si cifrano i backup?", [], ["m02"]),
    ("i03", "isolation", "Su che porta risponde la dashboard di Molo?", [], ["m03"]),
    ("i04", "isolation", "Cosa indica l'errore ML-77?", [], ["m04"]),
]
