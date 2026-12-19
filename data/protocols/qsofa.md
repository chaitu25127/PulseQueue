# qSOFA — quick Sequential Organ Failure Assessment (summary for this prototype)

> Research-prototype summary of a publicly described screening concept (Sepsis-3, Singer et al., JAMA 2016). Not clinical guidance.

## What qSOFA measures

qSOFA is a bedside screening score made of three items, each worth one point: respiratory rate of 22 breaths per minute or more; systolic blood pressure of 100 mmHg or less; and altered mentation (not fully alert). A total of 2 or 3 is called positive. It was proposed to flag patients outside the intensive care unit who may be at higher risk of poor outcome when infection is suspected. In this prototype the three components are read straight from the intake vitals and the sum is reported alongside NEWS2.

## What qSOFA is not

qSOFA is not a test for sepsis and does not diagnose infection, and it is not a stand-alone triage tool. A positive qSOFA does not prove anything by itself, and a negative qSOFA does not rule out serious illness. In the prototype, qSOFA is only one of several inputs: it feeds the ML feature set and, when positive (2 or more points), it sets a safety floor of at least Emergent (P2). The patient's full clinical picture and staff judgement always take precedence.

## Partial qSOFA in this prototype

When one of the three components is missing, qSOFA is summed over the components that are present and flagged as partial. Missing values are never assumed to be normal. The prototype does not raise a qSOFA floor on a partial score, because a missing mental-status or blood-pressure reading makes a positive score unreliable. Instead, missing core vitals are handled by the separate missing-data floors and by the ML model, which receives explicit missingness indicator features.

## How qSOFA interacts with the queued score

Each time a patient is scored the qSOFA result is stored with the other clinical inputs. If the score is positive, the decision trail records a qsofa_positive rule with its floor level so staff can see why the priority was raised. The explanation template adds the qSOFA value when it is 2 or more. Because qSOFA overlaps with NEWS2 (both use respiratory rate, blood pressure and consciousness), the two are not added together; the machine takes the single strongest floor rather than stacking them.
