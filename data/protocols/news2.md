# NEWS2 — National Early Warning Score 2 (summary for this prototype)

> Research-prototype summary of publicly available guidance (Royal College of Physicians, NEWS2, 2017). Not clinical guidance; always follow local hospital policy.

## What NEWS2 measures

NEWS2 aggregates seven routine parameters into one score: respiratory rate, oxygen saturation (SpO2), supplemental oxygen (air or oxygen), systolic blood pressure, heart rate, level of consciousness (alert or not), and temperature. Each parameter scores 0–3 points and the points are summed into a single total. It was designed to detect clinical deterioration and standardise the response to it. In this prototype the score is calculated deterministically from whichever readings are present; missing parameters contribute nothing and are never imputed.

## NEWS2 scoring bands

The prototype uses three transparent bands: a total of 0–4 is low, 5–6 is medium, and 7 or more is high. For context, a single parameter scoring 3 is also treated as significant in NEWS2 practice. In this prototype the machine applies deterministic safety floors: a total of 7 or more gives a floor of at least Emergent (P2), and a total of 9 or more gives a floor of Immediate (P1). Because floors act in addition to the ML model, a high NEWS2 can raise priority but can never lower it.

## Oxygen caveat and Scale 2

The standard NEWS2 chart has two SpO2 scales. Scale 1 applies to most patients. Scale 2 is reserved for patients with hypercapnic respiratory failure (for example some people with COPD) who are prescribed a lower target saturation by a clinician. This prototype uses Scale 1 for every patient and does not auto-select Scale 2. That is a deliberate simplification and an explicit limitation. Staff should interpret scores for patients on oxygen or with known CO2 retention in the light of local guidance.

## Missing parameters and partial scores

When one or more parameters are missing, NEWS2 is still summed over the available values, and the score is flagged as partial so that nobody mistakes it for a complete assessment. This is different from imputing a normal value. Because a partial score can understate risk, the prototype adds separate missing-data floors: if SpO2 or respiratory rate is missing the patient cannot be placed at Low priority (P5), and if three or more of the five core vitals (heart rate, respiratory rate, SpO2, systolic BP, consciousness) are missing the patient is treated as at least Urgent (P3).

## Limitations of NEWS2 in this prototype

NEWS2 is a general deterioration score, not a diagnosis and not a complete triage system. It gives limited weight to severe pain, bleeding, trauma, stroke-like symptoms and abdominal emergencies, which is exactly why the prototype also uses complaint red flags and an ML model. Thresholds here are simplified summaries for a research prototype and have not been validated. A low NEWS2 never proves a patient is safe.
