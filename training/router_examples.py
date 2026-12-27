"""Hand-authored development routing labels for the Phase 4 baseline comparison."""

# Fields are issue table, column, and separate fit, calibration, and validation descriptions.
EXAMPLES = {
    "W1": ("orders", "headers", (
        "Different vendor headers must be aligned to the canonical table schema.",
        "The export names its order identifier with an unfamiliar column alias.",
        "Identify a matching destination field for the renamed sales header.",
        "This spreadsheet switches the column names and table grain.",
        "Several source column headers do not line up with canonical fields.",
    ), (
        "Can the supplied header be mapped to our schema column?",
        "The file uses a different name for the gross amount column.",
    ), (
        "Match receipt headers against the canonical schema fields.",
        "A source header alias needs a table-compatible column mapping.",
    )),
    "W2": ("orders", "placed_at", (
        "Date punctuation and day month order prevent timestamp parsing.",
        "Digits in this amount have a currency symbol and unusual separators.",
        "The value is a localized number stored as text.",
        "A timestamp format needs parsing with the declared locale.",
        "Date text cannot be safely interpreted without format evidence.",
    ), (
        "The amount is text with a currency prefix.",
        "Slash dates disagree on day and month format.",
    ), (
        "The date string uses localized punctuation and an ambiguous day month order.",
        "The amount has a currency prefix and needs numeric parsing.",
    )),
    "W3": ("orders", "delivery_minutes", (
        "Duration is missing and an estimate may be suitable.",
        "A blank delivery time needs a separate estimated value.",
        "Missing applicable minutes for a completed delivery.",
        "Estimate a recoverable numeric gap without filling the observed value.",
        "The delivery duration cell is absent.",
    ), (
        "Delivery duration is missing for several fulfilled orders.",
        "An applicable numeric field is blank and could be estimated.",
    ), (
        "Completed orders have blank delivery minutes.",
        "Estimate the missing delivery time in a derived field.",
    )),
    "W4": ("orders", "status", (
        "A typo in the status label should match the approved vocabulary.",
        "Map this misspelled category to an approved term.",
        "The category string is a text alias.",
        "Normalize the delivery status spelling through the dictionary.",
        "A label has a misspelling and needs semantic normalization.",
    ), (
        "Use the status dictionary to fix a misspelled label.",
        "This category spelling is an approved text alias.",
    ), (
        "The status text is misspelled and has a canonical dictionary entry.",
        "Normalize category wording through the approved vocabulary.",
    )),
    "W5": ("orders", "external_order_id", (
        "Two transaction records might be repeated copies of the same receipt.",
        "An export was replayed and contains matching order IDs.",
        "Distinguish a duplicate transaction pair from similar orders.",
        "An order key appears twice for the same outlet and channel.",
        "Possible duplicate order after two overlapping exports.",
    ), (
        "Two receipt rows in overlapping exports may duplicate a transaction.",
        "Repeated order identifiers need comparison within the same outlet.",
    ), (
        "The receipt was exported twice and may be a duplicate order.",
        "Compare a repeated transaction key to its possible duplicate.",
    )),
    "W6": ("listings", "outlet_name", (
        "The listing uses a variant of an outlet name in the registry.",
        "Decide whether two addresses refer to the same branch.",
        "Outlet links must distinguish two branches of one brand.",
        "Resolve the restaurant outlet identity across directories.",
        "Compare outlet names and addresses to link the correct venue branch.",
    ), (
        "An outlet alias differs from the registry branch name.",
        "Two listings may refer to the same restaurant location.",
    ), (
        "The branch listing has a different outlet name than the registry.",
        "Resolve same brand outlets at distinct addresses without merging them.",
    )),
    "W7": ("orders", "gross_amount", (
        "The amount spikes above comparable orders and may be a genuine outlier.",
        "Flag an unusual high value without discarding the transaction.",
        "The gross is far outside the normal cohort range.",
        "A possible anomaly needs a review flag.",
        "A festival order looks like an extreme but plausible sales spike.",
    ), (
        "The order total is unusually high within its cohort.",
        "A genuine high-value spike should be flagged without changing its amount.",
    ), (
        "This extreme amount looks anomalous for the comparable outlet group.",
        "Flag an unusual gross spike for review.",
    )),
    "W8": ("orders", "status", (
        "Two sources disagree on the status of the same order.",
        "Conflicting witnesses report different values for one record.",
        "Rank the available source values for a concurrent disagreement.",
        "A source conflict requires evidence for the authoritative value.",
        "The same receipt has contradictory status updates at one time.",
    ), (
        "Two independent sources disagree about order status.",
        "There is a cross source conflict with two candidate values.",
    ), (
        "Independent records disagree on the same timely order status.",
        "A cross source disagreement needs an authoritative witness.",
    )),
    "REVIEW": ("unknown", "", (
        "The description is vague and there is no usable evidence.",
        "The source cannot establish a table grain or a target field.",
        "An unknown problem needs clarification from the owner.",
        "No reliable source metadata or usable context was supplied.",
        "Unclear issue with no candidate or evidence to assess.",
    ), (
        "The source owner must clarify an undocumented problem.",
        "There is not enough evidence to choose a worker.",
    ), (
        "No reliable evidence was supplied and the problem is unspecified.",
        "The user needs to clarify an unknown problem.",
    )),
}

EXACT = (
    ("SCHEMA_HEADER_ALIAS", "W1"), ("FORMAT_CURRENCY_TEXT", "W2"), ("MISSING_DELIVERY_MINUTES", "W3"),
    ("SEMANTIC_STATUS_TYPO", "W4"), ("DUPLICATE_EXPORT_ROW", "W5"), ("OUTLET_NAME_ALIAS", "W6"),
    ("ANOMALY_AMOUNT_SPIKE", "W7"), ("CONFLICT_ORDER_STATUS", "W8"),
)
