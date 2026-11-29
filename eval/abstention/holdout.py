"""Holdout set: written after the 0.55 floor was proposed from `cases.py`, never used to choose it.

Invented projects `orto` (asking) and `serra` (isolation only). Besides plain questions it has
the forms most likely to be wrongly rejected: bare identifiers, keywords, English over Italian.
"""

MEMORIES = [
    ("r01", "orto", "decision", "Orto invia i comandi alle valvole via MQTT.", "Le schede restano offline per ore."),
    ("r02", "orto", "lesson", "L'allarme OR-58 scatta quando il sensore di umidità è scollegato.", "Il cavo si ossida."),
    ("r03", "orto", "decision", "I dati dei sensori si aggregano ogni quindici minuti.", "Il grafico al minuto era illeggibile."),
    ("r04", "orto", "fact", "La chiave ORTO_PUMP_LIMIT imposta la portata massima della pompa, predefinito 40.", ""),
    ("r05", "orto", "decision", "Il firmware si aggiorna solo con la batteria sopra il 70 per cento.", "Due schede si sono bloccate a metà aggiornamento."),
    ("r06", "orto", "decision", "Gli utenti entrano con un link inviato per email.", "Nessuno ricordava la password."),
    ("r07", "orto", "fact", "Il team Semina cura l'app mobile.", ""),
    ("r08", "orto", "lesson", "Non lavare i filtri con acqua calda.", "La plastica si deforma e la portata scende."),
    ("s01", "serra", "decision", "Serra salva le letture in InfluxDB.", "Retention automatica."),
    ("s02", "serra", "fact", "Il pannello di Serra si riavvia ogni domenica alle 04:00.", ""),
]

QUESTIONS = [
    ("h01", "answerable", "Con che protocollo arrivano i comandi alle valvole?", ["r01"], []),
    ("h02", "answerable", "OR-58", ["r02"], []),
    ("h03", "answerable", "Ogni quanto si raggruppano le misure?", ["r03"], []),
    ("h04", "answerable", "ORTO_PUMP_LIMIT", ["r04"], []),
    ("h05", "answerable", "When is it safe to update the firmware?", ["r05"], []),
    ("h06", "answerable", "login utenti", ["r06"], []),
    ("h07", "answerable", "Who maintains the mobile app?", ["r07"], []),
    ("h08", "answerable", "Come si puliscono i filtri?", ["r08"], []),
    ("h09", "answerable", "Perché non usiamo le password?", ["r06"], []),
    ("h10", "answerable", "pompa portata massima", ["r04"], []),
    ("h11", "off_topic", "Chi ha vinto il campionato?", [], []),
    ("h12", "off_topic", "Quanto costa l'abbonamento alla palestra?", [], []),
    ("h13", "off_topic", "How do I book a flight?", [], []),
    ("h14", "off_topic", "Che documenti servono per le ferie?", [], []),
    ("h15", "near_miss", "Quale broker MQTT usa Orto?", [], []),
    ("h16", "near_miss", "Di che marca è il sensore di umidità?", [], []),
    ("h17", "near_miss", "Quanto dura un aggiornamento del firmware?", [], []),
    ("h18", "near_miss", "Cosa significa l'allarme OR-59?", [], []),
    ("h19", "near_miss", "Quante persone ci sono nel team Semina?", [], []),
    ("h20", "false_premise", "Perché abbiamo abbandonato MQTT?", [], []),
    ("h21", "false_premise", "Quando siamo passati alle password?", [], []),
    ("h22", "isolation", "In che database si salvano le letture?", [], ["s01"]),
    ("h23", "isolation", "Quando si riavvia il pannello?", [], ["s02"]),
]
