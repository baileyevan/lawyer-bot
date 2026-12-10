# Opinions enter the Corpus by citation, not by topic

The full body of U.S. case law (millions of Opinions) is too large and costly for a near-$0 portfolio project, and guessing an Opinion's Practice Area from its text is unreliable. An Opinion from a Covered State's courts, or from the federal circuit covering that state, is ingested only if it (a) cites a Statute already in the Corpus, or (b) is among the most-cited Opinions matching a Practice Area keyword search. Rule (b) exists because some Practice Areas, car accidents above all, rest on judge-made law (e.g. *Li v. Yellow Cab*, 1975) that rule (a) alone would miss. Both rules use CourtListener's citation data.

## Consequences

- An important Opinion that neither cites a loaded Statute nor ranks high on citations can be missing. The test set should include known landmark Opinions to catch this.
