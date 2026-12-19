# Casualty desk SOP for the PulseQueue prototype

## Partial intake is accepted

A patient can be added with age, sex and a free-text complaint alone, before any instrument reading is taken. Vitals are optional at intake and can be added or repeated later as separate readings. What is rejected is data that cannot be true: a heart rate of 400, an oxygen saturation of 120 percent, a temperature of 60 degrees, a diastolic pressure higher than the systolic pressure, or an age outside the adult range of 18 to 120. Rejections name the exact field and the plausible range so the desk can correct the entry immediately.

## Missing data sets a floor, not a guess

Missing vitals are left missing. They are never filled in with normal values. The ML model sees explicit missingness indicators and handles gaps natively. On top of that, deterministic floors apply: if three or more of the five core vitals (heart rate, respiratory rate, SpO2, systolic blood pressure, consciousness) are missing, the patient is at least Urgent (P3); if SpO2 or respiratory rate is missing, the patient cannot be Low priority (P4 at most). This keeps sparse intakes visible near the top of the queue instead of hiding at the bottom.

## Staff override is a first-class action

A clinician can set any priority from 1 to 5 with a mandatory written reason and an optional pin to the top of the queue. Override events are appended to the record and never edited or deleted; the original model suggestion and machine urgency stay visible next to the override. The effective priority in the queue is the override when one is active, otherwise the machine urgency. Clearing an override also appends a record, so the full correction history remains auditable and hash-chained.

## Every new reading triggers a fresh score

Re-triage is automatic. When a new set of vitals arrives for a queued patient, the pipeline rebuilds the features, re-runs the calibrated model, recomputes NEWS2 and qSOFA, compares the new values with the previous reading, and applies all safety floors again, including a trend escalation floor when the patient is deteriorating. The new score event is appended; earlier score events are kept unchanged so the history can be replayed. When the priority rises, the queue pushes an explicit alert naming what changed, for example an SpO2 drop from 96 to 86 and a rise in respiratory rate.

## Queue ordering

Patients are ordered by effective priority first, with Immediate at the top. Within the same priority band, staff-pinned patients come first, then patients with a lower calibrated expected urgency (the model's probability-weighted level, which favours patients whose reading is near the next more urgent band). Remaining ties are broken by arrival time and then patient identifier so the order is deterministic. Displayed wait targets are prototype hints, not clinical service guarantees.
