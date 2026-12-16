from candidate_extractor import extract_amounts

examples = [
    "Payment amount is USD 1,250,000.00.",
    "Distribution of EUR 480,500 from the sale.",
    "Corrected invoice is GBP 18,400.00.",
    "The earlier figure of GBP 14,800 was wrong.",
    "Please pay 500 USD.",
    "Total amount is USD 250,000, payable tomorrow."
]

for text in examples:

    print(f"\nInput: {text}")

    candidates = extract_amounts(text)

    for candidate in candidates:
        print(
            f"Amount: {candidate.amount}, "
            f"Currency: {candidate.currency}"
        )