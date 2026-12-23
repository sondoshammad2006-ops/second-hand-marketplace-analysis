"""Deterministic category-label evidence, never product classification."""
import json, re, unicodedata
EXPERIMENT = "Candidate evidence; application requires an approved decision"

def singular(word):
    # Limited English inflection support for matching only, never renaming.
    if len(word) > 4 and word.endswith('ies'):
        return word[:-3] + 'y'
    if word.endswith(('sses', 'shes', 'ches', 'xes', 'zes')):
        return word[:-2]
    if len(word) > 3 and word.endswith('s') and not word.endswith(('ss', 'us', 'is')):
        return word[:-1]
    return word


def tokens(label, config):
    text = unicodedata.normalize('NFKC', label).casefold().replace('&', ' and ')
    return [singular(config['spelling_variants'].get(w, w)) for w in re.findall(r'[^\W_]+', text)]


def contains(phrase, label_tokens, config):
    needle = tokens(phrase, config)
    return any(label_tokens[i:i+len(needle)] == needle for i in range(len(label_tokens)-len(needle)+1))


def matched_rule(label, rule, config):
    terms = tokens(label, config)
    hits = [x for x in rule['terms'] if contains(x, terms, config)]
    patterns = [p for p in rule.get('cooccurrence', []) if all(contains(x, terms, config) for x in p)]
    if not hits and not patterns:
        return None
    excluded = [x for x in rule['exclude'] if contains(x, terms, config)]
    accessory_hits = [x for x in config['accessory_words'] if contains(x, terms, config)]
    if rule['block_accessories'] and accessory_hits:
        excluded += ['accessory scope: ' + ', '.join(accessory_hits)]
    covered = set(t for h in hits for t in tokens(h, config))
    covered.update(t for pattern in patterns for h in pattern for t in tokens(h, config))
    return dict(family=rule['id'], destination=rule['canonical'], hits=hits,
                cooccurrence=patterns, exclusions=excluded, covered=sorted(covered))


def suggest_category(label, counts, config):
    """Organize category-name hypotheses; never classify the underlying items."""
    families = [r for r in config['families'] if r['canonical'] in counts]
    canonical = set(config['canonical_destinations'])
    label_tokens = tokens(label, config)
    vague = any(contains(w, label_tokens, config) for w in config['vague_words'])
    base = dict(source_category=label, records=counts[label], destination='', family='',
                matched_evidence='', reason='', status=EXPERIMENT)
    if label in canonical:
        base.update(disposition='CANONICAL_RETAIN', reason='Explicit canonical destination retained regardless of frequency.')
        return base
    if vague:
        base.update(disposition='UNMATCHED', reason='Vague residual label gives no product-family evidence; retain without inferring from products.')
        return base
    matches = [m for r in families if (m := matched_rule(label, r, config))]
    base['matched_evidence'] = json.dumps(matches, ensure_ascii=False)
    base['matched_rule_ids'] = '; '.join(m['family'] for m in matches)
    base['candidate_destinations'] = '; '.join(dict.fromkeys(m['destination'] for m in matches))
    usable = [m for m in matches if not m['exclusions']]
    if len(usable) > 1:
        base.update(disposition='AMBIGUOUS', reason='Conflicting families: ' + ', '.join(m['family'] for m in usable))
    elif len(usable) == 1:
        selected = usable[0]
        covered = set(selected['covered'])
        generic = set(tokens(' '.join(config['generic_suffix_words']), config))
        substantive = [t for t in label_tokens if t not in {'and','of','for','the','a','an','used'}]
        unknown_segments = []
        for part in re.split(r'\b_and_\b|\band\b|[&/+]', label.casefold()):
            part_tokens = set(tokens(part, config)) - generic - {'of','for','the','a','an','used'}
            if part_tokens and not part_tokens.intersection(covered):
                unknown_segments.append(part.strip())
        if substantive and substantive[-1] not in covered | generic:
            unknown_segments.append('unmatched final scope word: ' + substantive[-1])
        if unknown_segments:
            base.update(disposition='AMBIGUOUS', reason='A family keyword does not account for the whole label: ' + '; '.join(unknown_segments))
        else:
            rule = next(r for r in families if r['id'] == selected['family'])
            base.update(disposition='PROPOSED', destination=selected['destination'], family=selected['family'],
                        reason=rule['basis'] + ' Rule match is a review hypothesis, not verified semantic equivalence.')
    elif matches or any(contains(w, label_tokens, config) for w in config['accessory_words']):
        reason = ('All matched rules are blocked: ' + '; '.join(m['family'] + ' [' + ', '.join(m['exclusions']) + ']' for m in matches)
                  if matches else 'Accessory label has no compatible configured family; its type is unresolved')
        base.update(disposition='AMBIGUOUS', reason=reason + '. Retain the existing category.')
    else:
        base.update(disposition='UNMATCHED', reason='No defined family pattern matches. Retain; no further decision is required unless extending the rule vocabulary is worthwhile.')
    return base


