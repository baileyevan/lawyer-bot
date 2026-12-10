# Lawyer Bot

A portfolio chatbot that answers everyday U.S. legal questions with **Legal Information** drawn from statutes, regulations and court opinions, tailored to the user's **Jurisdiction**.

## Language

### Sources of law

**Authority**:
Any primary legal source the bot can retrieve and cite: a **Statute**, a **Regulation** or an **Opinion**.
_Avoid_: Document, law (when meaning a specific source)

**Statute**:
A section of a code enacted by a legislature (e.g. the U.S. Code, the Official Code of Georgia).
_Avoid_: Law, act (when meaning a single section)

**Regulation**:
A rule issued by an executive agency under a **Statute** (e.g. the Code of Federal Regulations).
_Avoid_: Rule, policy

**Opinion**:
A court's written decision in a case, which can interpret **Statutes** and bind lower courts.
_Avoid_: Case (ambiguous), ruling, decision

**Corpus**:
The set of **Authorities** the bot has ingested and can retrieve from.
_Avoid_: Database, knowledge base, "all the law"

**As-of Date**:
The date of the snapshot an **Authority** was loaded from. It is shown with every answer so the user knows how current the law is.
_Avoid_: Version, last updated

### Scope

**Jurisdiction**:
The government whose law applies to a question: the federal government, or one **Covered State**.
_Avoid_: Location, region

**Covered State**:
A state whose **Statutes** and **Opinions** are in the **Corpus**. Georgia is always one.
_Avoid_: Supported state

**Practice Area**:
A category of common, everyday legal problems the bot is tuned for (e.g. car accidents, landlord–tenant). Niche areas are out of scope.
_Avoid_: Topic, category, domain

### Answers

**Intake**:
The 2–4 follow-up questions the bot asks about a user's situation before giving an **Issue Assessment**, as a lawyer would at a first meeting.
_Avoid_: Questionnaire, form

**Legal Information**:
An explanation of what the law says and how courts treat situations like the user's, with cited **Authorities**. It is what the bot gives.
_Avoid_: Legal advice

**Legal Advice**:
A recommendation of what a specific person should do in their specific situation (e.g. "you should sue"). It is what the bot never gives.

**Issue Assessment**:
The bot's answer to "is this worth taking to court?": the elements of the likely claim, deadlines, factors that strengthen or weaken it, and a **Referral**. It contains no verdict.
_Avoid_: Case evaluation, recommendation, verdict

**Referral**:
A pointer to human help: a lawyer-referral service, legal aid or small-claims court self-help.
