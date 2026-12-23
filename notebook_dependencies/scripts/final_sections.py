"""Evidence-linked final insights and an idempotent notebook narrative refresh."""
import json
import re
import pandas as pd

CONDITION_LABELS = {1: "Very poor", 2: "Poor", 3: "Fair", 4: "Good", 5: "Like new"}


def age_condition_associations(frame):
    """Available-pair Spearman correlations; age and ratings share units across currencies."""
    rows = []
    for label, category in [("All categories", None), ("Electronics", "Electronics"), ("Furniture", "Furniture")]:
        selected = frame if category is None else frame.loc[frame.category == category]
        pairs = selected[["age", "condition"]].dropna().astype(float)
        coefficient = float("nan")
        if len(pairs) >= 3 and pairs.age.nunique() > 1 and pairs.condition.nunique() > 1:
            coefficient = pairs.age.rank(method="average").corr(pairs.condition.rank(method="average"))
        rows.append({"Scope": label, "Available pairs": len(pairs), "Spearman rho": coefficient})
    return pd.DataFrame(rows)


def insight_evidence(frame, tables):
    """Exactly five evidence sets, calculated from existing finalized variables."""
    prices = tables["price_descriptive_by_currency"]
    ils = prices.loc[prices.currency == "ILS"].iloc[0]
    age = tables["reported_age_descriptive"].iloc[0]
    combined = pd.DataFrame([
        {"Variable": "ILS listing price", "Unit": "ILS", "n": int(ils["n"]),
         "Mean": ils["mean"], "Median": ils["median"], "Minimum": ils["minimum"], "Maximum": ils["maximum"]},
        {"Variable": "Reported approximate item age", "Unit": "years", "n": int(age["n"]),
         "Mean": age["mean"], "Median": age["median"], "Minimum": age["minimum"], "Maximum": age["maximum"]},
    ])
    correlations = tables["correlations_by_currency"]
    condition_price = correlations.loc[
        (correlations.currency == "ILS") & (correlations["first"] == "condition")
        & (correlations["second"] == "price") & (correlations.method == "spearman")
    ]
    category_prices = tables["price_by_category_currency"]
    category_prices = category_prices.loc[
        (category_prices.currency == "ILS") & category_prices.category.isin(["Electronics", "Furniture", "Books"]),
        ["currency", "category", "n", "median", "mean"],
    ]
    condition_ages = []
    for score, label in CONDITION_LABELS.items():
        values = frame.loc[frame.condition.eq(score), "age"].dropna()
        condition_ages.append({"Condition": f"{score} - {label}", "Available observations": len(values),
                               "Median reported age (years)": values.median()})
    return [
        ("Insight 1 evidence: separate price and reported-age distributions", combined),
        ("Insight 2 evidence: condition and price in ILS", condition_price),
        ("Insight 3 evidence: all condition ratings", tables["condition_frequency"]),
        ("Insight 4 evidence: category prices in ILS", category_prices),
        ("Insight 5 evidence: reported age by condition", pd.DataFrame(condition_ages)),
    ]


def insight_texts(frame, tables):
    price = tables["price_descriptive_by_currency"].set_index("currency").loc["ILS"]
    age = tables["reported_age_descriptive"].iloc[0]
    evidence = insight_evidence(frame, tables)
    correlation = evidence[1][1].iloc[0]
    counts = tables["condition_frequency"].set_index("condition")["count"]
    share = 100 * (int(counts["4"]) + int(counts["5"])) / len(frame)
    categories = evidence[3][1].set_index("category")
    associations = age_condition_associations(frame).set_index("Scope")
    ages = evidence[4][1]["Median reported age (years)"].tolist()
    ordered_medians = ", ".join(f"{value:g}" for value in ages[:-1]) + f" and {ages[-1]:g}"
    overall = associations.loc["All categories"]
    electronics = associations.loc["Electronics"]
    furniture = associations.loc["Furniture"]
    return [
        f"""### Insight 1: Extreme Values Make Means Less Representative of Typical Prices and Reported Ages

Among {int(price['n']):,} available ILS listing prices, the mean is {price['mean']:,.2f} ILS, the median is {price['median']:g} ILS and the maximum is {price['maximum']:,.0f} ILS. Separately, {int(age['n']):,} reported approximate item ages have mean {age['mean']:.3f} years, median {age['median']:g} years and maximum {age['maximum']:g} years. Figures 03, 05 and 06 show the right tails.

These extremes make the means poor standalone descriptions of a typical observation. Medians and quartiles describe the middle more clearly: the middle half of ILS prices spans {price['q1']:g}–{price['q3']:g} ILS, while reported ages span {age['q1']:g}–{age['q3']:g} years. The mean still describes the arithmetic average; it should not be used alone as a marketplace quotation.

Buyers and sellers should compare similar items and consider the distribution rather than assume the overall average describes an ordinary listing. These are recorded listing prices and approximate ages, not verified transactions, manufacturing dates or durations of use. The {int(age['missing_age'])} missing ages remain missing; uncertain estimates, mixed product types and sale scopes limit generalization.""",
        f"""### Insight 2: Condition Has a Weak Overall Association with Price

For {int(correlation['pairwise_n']):,} ILS observations with both variables available, Spearman's ρ = {correlation['coefficient']:.3f}. This weak positive association and the overlapping distributions in Figure 07 show that condition ratings alone provide limited guidance for ordering prices across this heterogeneous sample.

A buyer or seller should compare relevant item types and condition details rather than apply one price expectation to a rating. The weak overall relationship does not establish that condition is irrelevant within every category. Subjective ratings, missing information, product mix and possible repeated listings affect interpretation; neither causation nor untested predictive accuracy is inferred.""",
        f"""### Insight 3: Good and Like-New Items Are More Heavily Represented

Rating 4 accounts for {int(counts['4']):,} observations and rating 5 for {int(counts['5']):,}; together they represent {int(counts['4'] + counts['5']):,} of {len(frame):,} observations ({share:.2f}%). The {int(counts['Missing'])} missing ratings remain in this denominator (Figure 04).

The sample therefore contains more evidence about items reported as Good or Like new. Larger groups permit more detailed descriptive comparisons, while ratings 1 and 2 contain only {int(counts['1'])} and {int(counts['2'])} observations and may support less stable subgroup comparisons. Rating 3 has {int(counts['3'])} observations, more than rating 5, so lower ratings are not uniformly less represented.

Marketplace comparisons should reflect this uneven coverage. Greater group size does not make an individual rating more accurate: students supplied these subjective assessments, and they were not independently verified. These proportions describe the collected sample, not all second-hand goods.""",
        f"""### Insight 4: Median Prices Differ Across Product Categories

For ILS-priced observations, the median is {categories.loc['Electronics','median']:g} ILS for Electronics (n = {int(categories.loc['Electronics','n'])}), {categories.loc['Furniture','median']:g} ILS for Furniture (n = {int(categories.loc['Furniture','n'])}), and {categories.loc['Books','median']:g} ILS for Books (n = {int(categories.loc['Books','n'])}). Figure 09 shows category-specific price distributions; Figure 12 displays condition–price comparisons within categories.

Comparing similar products within a relevant category is a more useful starting point than relying only on a marketplace-wide reference. These broad groups still contain different item types, models, ages and conditions. Their medians are descriptive reference points rather than causal category effects or recommended selling prices, and do not establish that category is a stronger predictor than condition.""",
        f"""### Insight 5: Older Reported Items Tend to Receive Lower Condition Ratings

Among {int(overall['Available pairs']):,} observations with reported age and condition available, Spearman's ρ = {overall['Spearman rho']:.3f}. Median reported ages decrease across ratings 1–5: {ordered_medians} years, respectively. Figure 18 and the evidence table below show this ordered pattern.

The association also appears within Electronics (ρ = {electronics['Spearman rho']:.3f}, n = {int(electronics['Available pairs'])}) and Furniture (ρ = {furniture['Spearman rho']:.3f}, n = {int(furniture['Available pairs'])}). Reported age therefore gives useful context for interpreting a condition assessment, rather than relying on a rating in isolation. Buyers and sellers should consider both attributes alongside the description and photographs.

This is a bivariate association. Ages are unverified estimates, ratings are subjective and missingness may affect the available sample. Possible repeated listings remain. Cross-sectional differences do not establish causation or demonstrate how an individual product deteriorates over time."""
    ]


def reflection():
    return "This project showed that cleaning involves methodological choices as well as correcting invalid values. Consistent category definitions made comparisons clearer, while retaining missing and uncertain information avoided unsupported assumptions. Preserving original values and documenting rules made those choices transparent and reproducible. The heterogeneity of student-collected listings also showed why statistical patterns require context and explicit limits on interpretation."


def limitations():
    return "## Phase 5: Limitations and Reflection\n\nSome information is missing: 385 observations have no reported age, 33 have no available price, and 21 have no condition rating. Available-case analyses may be biased if missing items differ systematically from complete observations. Prices with unidentified currency cannot enter a meaningful currency-specific price comparison.\n\nCondition ratings are subjective and reported ages are often estimates. Some extreme or model-inconsistent ages remain explicitly flagged. The analysis describes these reported values and does not certify their accuracy. Image lookup candidates do not establish that the photographed object matches the observation; some associations still require visual review.\n\nThe initial cleaned baseline had 84 category labels. The approved consolidation produces 25 categories using rule-supported category proposals, the kitchen/household merge and documented review evidence, with overlapping personal-care labels consolidated under Health and personal care. The 43 rule-supported proposals and the review of 26 source labels are historical stage counts. Broad groups improve readability but can hide differences between item types. Rules use human-defined vocabulary and exclusions rather than independently discovered semantics, and can miss synonyms or overmatch qualified labels. Two mixed categories require documented record-specific splits. These exceptions do not establish a general product classifier. Original and previous labels remain available for traceability and alternative representations.\n\nSuspected duplicates remain because common physical-item identity is unconfirmed and resolution is on instructor hold. Twelve observations in six reviewed groups may overrepresent some listings. The class submissions are a convenience sample, not independent random draws from a marketplace. Prices can mix asking and selling amounts, unusual sale scopes, and different collection contexts. The 35 unidentified currencies and ten generic dollar values treated as USD under a documented convention create additional uncertainty. No exchange-rate conversion was attempted.\n\nFor predictive modeling, category granularity, leakage from repeated listings, missingness and the intended target would need fresh evaluation. The current descriptive results do not validate a prediction model or justify causal claims.\n\nFuture collection should use a standardized form with category guidance, ISO currency codes, unique item identifiers and explicit unknown options. Written condition-rating criteria, the basis for age estimates, collection dates and source links would improve comparability. Checking images and suspected repeated listings before integration would improve traceability while preserving uncertain cases for documented review.\n\n**Reflection.** This project showed that cleaning involves methodological choices as well as correcting invalid values. Consistent category definitions made comparisons clearer, while retaining missing and uncertain information avoided unsupported assumptions. Preserving original values and documenting rules made those choices transparent and reproducible. The heterogeneity of student-collected listings also showed why statistical patterns require context and explicit limits on interpretation.\n"


def refresh_notebook(path, frame, tables):
    """Replace only the agreed Phase 4 block and Phase 5 narrative; preserve earlier explanations."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    start = next(i for i, c in enumerate(cells)
                 if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## Phase 4:"))
    end = next(i for i in range(start + 1, len(cells))
               if cells[i]["cell_type"] == "markdown" and "".join(cells[i]["source"]).startswith("## Phase 5:"))
    existing = [c for c in cells[start:end] if c["cell_type"] == "markdown"
                and re.match(r"### Insight \d+:", "".join(c["source"]))]
    if len(existing) != 5:
        raise ValueError("Expected the five existing insight sections")
    introduction = dict(cell_type="markdown", id=cells[start].get("id", "phase4-introduction"), metadata={},
                        source=["## Phase 4: Insight Discovery\n\n",
                                "The five findings below use the finalized dataset and available observations. Supporting figures are embedded once in Phase 3 and cited by number here; the accompanying tables retain the numerical evidence.\n"])
    revised = [introduction]
    for i, text in enumerate(insight_texts(frame, tables)):
        revised.append(dict(cell_type="markdown", id=existing[i].get("id", f"final-insight-{i+1}"),
                            metadata={"phase": 4}, source=(text + "\n").splitlines(keepends=True)))
        code = []
        if i == 0:
            code.append("from final_sections import insight_evidence, age_condition_associations\n")
        code += [f"title, evidence = insight_evidence(frame, tables)[{i}]\n", "show_table(evidence, title)\n"]
        if i == 4:
            code.append("show_table(age_condition_associations(frame), 'Age–condition associations: overall and within categories')\n")
        revised.append(dict(cell_type="code", id=f"insight-evidence-{i+1}",
                            metadata={"phase": 4, "insight_evidence_index": i},
                            source=code, execution_count=None, outputs=[]))
    phase5 = dict(cells[end])
    phase5["source"] = limitations().splitlines(keepends=True)
    notebook["cells"] = cells[:start] + revised + [phase5] + cells[end+1:]
    return notebook
