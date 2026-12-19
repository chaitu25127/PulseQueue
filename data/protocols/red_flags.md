# Red flags — complaint findings that bypass the model

## Why red flags exist

An ML model learns what is common in its training data. Rare but dangerous wording can be under-weighted, and a synthetic model has never seen a real emergency. Red flags are explicit, hand-written findings taken from the patient's complaint that force a minimum priority regardless of what the model or the vital-sign score suggests. They are a deterministic safety net that can raise priority but never lower it. They do not diagnose anything; they only say the patient should be reviewed sooner rather than later.

## The eight red flags in the prototype

The controlled vocabulary has eight codes: chest pain (chest pain, pressure, tightness or heaviness); severe breathlessness (cannot breathe or severe difficulty breathing); active bleeding (heavy bleeding, vomiting blood or blood in stool); altered mentality (unconscious, fainting, seizure, confusion or not responding); stroke signs (face drooping, one-sided weakness, slurred speech or sudden vision loss); severe abdominal pain (severe or worst-ever abdominal pain); major trauma (road accident, fall from height, head injury, deep wound or suspected fracture); and shock signs (cold and clammy, cold sweat or very pale).

## Single red flag: at least Emergent

When exactly one red flag is present and nothing else raises the floor, the prototype sets a floor of at least Emergent (P2). That means a patient whose complaint contains a red flag cannot be queued as Urgent, Standard or Low by the model alone. Staff can still override the priority with a written reason, and that action is recorded immutably. The floor is a lower bound on urgency, so if the model already suggested Immediate the floor does not change the result.

## Multiple red flags or a red flag with a critical vital: Immediate

Two combinations are treated as Immediate (P1) in this prototype: two or more red flags at once, or any red flag together with at least one critical vital sign. Critical vitals include very low oxygen saturation, a high respiratory rate, very low systolic blood pressure, an extreme heart rate, extreme temperature, or reduced consciousness. The rule is intentionally conservative. Over-triage uses capacity; under-triage can cost a life, so the design accepts more false alarms at the top of the queue.

## Red flags are extracted from text and can be missed

Red flags come from the patient's own words, mapped through a structured LLM extraction with a local keyword and classifier fallback. Extraction can miss a red flag if the patient describes it unusually, and negation handling is simple. The absence of an extracted red flag never rules anything out. Staff should read the complaint text themselves, add readings as they become available, and override the queue whenever their judgement differs from the machine.
