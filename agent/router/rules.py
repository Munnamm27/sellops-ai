"""Tier 1a: keyword rules. Free and instant; trusted only when exactly one intent matches."""

import re
from typing import Optional

from agent.router.intents import Intent

# Latin words use \b; Bangla script has no reliable word boundary, so it matches as substrings
PATTERNS = {
    "order_status": r"\border\s*(kothay|koi|kobe|status|track)|\bkobe\s*(pabo|asbe|deliver)|\btrack"
    r"|\bwhere\s+is\s+my\s+order|অর্ডার\s*(কোথায়|কই)|কবে\s*পাব",
    "payment": r"\b(bkash|bikash|nagad|rocket|payment|pay)\b|\bkoto\s*taka\s*(dite|pathabo)|বিকাশ|নগদ|পেমেন্ট|টাকা\s*পাঠা",
    "handoff": r"\b(manush|human|agent|representative|complain|complaint|refund|scam|fraud)\b|অভিযোগ|মানুষ|রিফান্ড",
    "place_order": r"\border\s*(korbo|korte|dibo|dite|confirm)|\b(nibo|kinbo|kinte)\b"
    r"|\b(buy|place\s+an?\s+order)\b|অর্ডার\s*কর|নিব|কিনব",
    "product_query": r"\b(price|dam|daam|koto|ache|available|stock|size|colou?r|variant)\b|দাম|আছে|কত|সাইজ|কালার",
    "faq": r"\b(policy|warranty|guarantee|exchange|showroom|outlet|opening\s+hours?)\b|\bshop\s*(kothay|koi|address)|\bdelivery\s*charge"
    r"|\b(koto|koy)\s*din\s*(lage|lagbe)|ওয়ারেন্টি|গ্যারান্টি|এক্সচেঞ্জ|শোরুম|কত\s*দিন\s*লাগ|ডেলিভারি\s*চার্জ",
    "small_talk": r"^\W*(hi|hello|hey|salam|assalamu\s*alaikum|thanks|thank\s+you|thx|ok|okay|bye)\W*$|ধন্যবাদ|সালাম",
}
COMPILED = {intent: re.compile(pattern, re.IGNORECASE) for intent, pattern in PATTERNS.items()}


def match(text: str) -> Optional[Intent]:
    hits = [intent for intent, pattern in COMPILED.items() if pattern.search(text)]
    # "koto taka dite hobe" hits payment and product_query: ambiguous, let the next tier decide
    return hits[0] if len(hits) == 1 else None
