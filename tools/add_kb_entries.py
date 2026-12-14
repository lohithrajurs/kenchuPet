"""Add missing knowledge base entries for common pet care topics."""
import json, os

KB_PATH = os.path.join(os.path.dirname(__file__), "..", "ai", "knowledge_base.json")

with open(KB_PATH, encoding="utf-8") as f:
    kb = json.load(f)

# Add default priority to all existing items
for it in kb:
    if "priority" not in it:
        it["priority"] = 1

existing_ids = {it["id"] for it in kb}

NEW_ENTRIES = [
  {
    "id": "dog-add002", "topic": "Puppy nutrition",
    "species": "dog", "priority": 2,
    "keywords": ["puppy food", "puppy feeding", "puppy diet", "how much to feed puppy", "puppy nutrition", "what to feed puppy"],
    "question": "What should I feed my puppy and how often?",
    "answer": "Puppies need food specially formulated for growth — look for labels that say 'complete nutrition for puppies' or 'growth'. Feed 3-4 times a day up to 6 months, then twice daily. Measure portions following the pack guidance for your puppy's expected adult weight. Avoid human food, especially grapes, raisins, onions, garlic, chocolate, and xylitol (found in sugar-free products). Fresh water should always be available. Ask your vet for a feeding plan at your first vaccination appointment.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "cat-add002", "topic": "Kitten nutrition",
    "species": "cat", "priority": 2,
    "keywords": ["kitten food", "kitten feeding", "kitten diet", "how much to feed kitten", "what to feed kitten"],
    "question": "What should I feed my kitten and how often?",
    "answer": "Kittens need high-protein food labelled 'complete for kittens' — their nutritional needs differ from adult cats. Feed 3-4 small meals a day up to 6 months, then gradually reduce to twice daily. Wet food supports hydration; dry food supports dental health. Never feed dog food to cats as it lacks taurine, an essential nutrient for feline heart and eye health. Always have fresh water available. Discuss a feeding schedule with your vet at the first check-up.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "dog-add003", "topic": "Senior dog care",
    "species": "dog", "priority": 2,
    "keywords": ["senior dog", "old dog", "ageing dog", "elderly dog", "older dog"],
    "question": "How should I care for my senior dog?",
    "answer": "Dogs are generally considered senior from age 7 (earlier for large breeds). Senior dogs benefit from: twice-yearly vet check-ups, joint supplements (ask your vet about glucosamine/omega-3), senior-formula food with adjusted calories, gentle exercise adapted to their ability, dental checks, and monitoring for lumps, weight changes, increased thirst or confusion. Keep routines consistent — older dogs cope less well with sudden changes.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "cat-add003", "topic": "Senior cat care",
    "species": "cat", "priority": 2,
    "keywords": ["senior cat", "old cat", "ageing cat", "elderly cat", "older cat"],
    "question": "How should I care for my senior cat?",
    "answer": "Cats are considered senior from about age 10-11. Key things to monitor: weight loss (common with hyperthyroidism, diabetes, or kidney disease), increased thirst or urination, changes in grooming, stiffness or reluctance to jump. Senior cats benefit from twice-yearly vet visits, senior-formula food, easy-access litter trays (lower sides), comfortable warm spots, and gentle play. Blood tests can detect thyroid and kidney disease early when treatment is most effective.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "dog-add004", "topic": "Dog fever",
    "species": "dog", "priority": 2,
    "keywords": ["dog fever", "dog temperature", "dog hot", "dog feels hot", "high temperature dog"],
    "question": "How do I know if my dog has a fever and what should I do?",
    "answer": "Normal dog temperature is 38-39.2 degrees C. Signs of fever: lethargy, loss of appetite, shivering, coughing, or nasal discharge. The only reliable check is a rectal thermometer. Do NOT give human paracetamol, ibuprofen or aspirin — these are toxic to dogs. If temperature exceeds 39.5 degrees or your dog seems very unwell, see a vet the same day. For mild suspected fever, ensure access to fresh water and monitor closely.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "cat-add004", "topic": "Cat fever",
    "species": "cat", "priority": 2,
    "keywords": ["cat fever", "cat temperature", "cat feels hot", "high temperature cat"],
    "question": "How do I know if my cat has a fever?",
    "answer": "Normal cat temperature is 38-39.2 degrees C. Signs of fever in cats: lethargy, loss of appetite, shivering, warm ears, rapid breathing, or hiding. Never give ibuprofen, paracetamol or aspirin to cats — these are fatal. A cat with suspected fever that is also not eating or vomiting needs vet attention the same day. Cats tend to hide illness, so behaviour changes often indicate a problem.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "dog-add005", "topic": "Dog neutering",
    "species": "dog", "priority": 2,
    "keywords": ["spay", "neuter", "castrate", "desex", "dog neuter", "dog spay", "castration"],
    "question": "Should I neuter or spay my dog, and when?",
    "answer": "Neutering prevents unwanted pregnancies and reduces risks of certain cancers and pyometra (uterine infection). Timing depends on breed and size: small breeds are often neutered at 6 months; large breeds may benefit from waiting until 12-18 months for skeletal maturity. Discuss with your vet as the best timing is individual. Recovery from routine neutering typically takes 10-14 days.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "cat-add005", "topic": "Cat neutering",
    "species": "cat", "priority": 2,
    "keywords": ["spay cat", "neuter cat", "desex cat", "castrate cat"],
    "question": "When should I neuter or spay my cat?",
    "answer": "Cats are typically neutered from 4-6 months. Early neutering prevents unwanted pregnancies (cats can get pregnant from 4 months) and reduces spraying, roaming and fighting in males. Spaying prevents pyometra and reduces mammary tumour risk. Indoor cats still benefit. Recovery is usually 7-10 days. Keep the cat indoors while healing.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "both-add004", "topic": "Pet anxiety",
    "species": "both", "priority": 2,
    "keywords": ["anxiety", "stressed", "fearful", "nervous", "scared", "pet stress", "pet anxiety"],
    "question": "My pet seems anxious and stressed — what can I do?",
    "answer": "Signs of anxiety: hiding, excessive vocalisation, panting, destructive behaviour, eliminating indoors, or aggression. Common triggers: loud noises, new environments, changes in routine, being left alone. Strategies that help: consistent routine, safe hiding spots, calming pheromone diffusers (Adaptil for dogs, Feliway for cats), positive reward-based training, and gradual desensitisation. For severe anxiety, see a vet to rule out pain and consider a veterinary behaviourist.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "both-add005", "topic": "Pet insurance",
    "species": "both", "priority": 1,
    "keywords": ["pet insurance", "insurance", "vet bills", "cost of vet", "vet costs"],
    "question": "Is pet insurance worth it?",
    "answer": "Vet costs can be significant — emergency surgery or chronic disease management can cost thousands. Insurance spreads this risk. When choosing a policy: check if conditions are covered for life or just a fixed period, check the annual limit, and the excess. Policies taken when pets are young and healthy are cheaper and cover more. If you cannot afford insurance, a dedicated savings account helps. Never delay vet care due to cost without asking the clinic about payment plans.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "dog-add006", "topic": "Dog food amounts",
    "species": "dog", "priority": 2,
    "keywords": ["how much to feed dog", "dog food amount", "dog portion", "how much food dog", "dog feeding amount"],
    "question": "How much food should I give my dog each day?",
    "answer": "The right amount depends on weight, age, activity level, and the specific food. Start with the feeding guide on the packet (based on current or ideal weight). You should be able to feel the ribs without pressing hard, but not see them. Most adult dogs do well with two meals a day. Treats should be no more than 10% of daily calories. If your dog is gaining or losing weight unexpectedly, ask your vet to check.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "cat-add006", "topic": "Cat food amounts",
    "species": "cat", "priority": 2,
    "keywords": ["how much to feed cat", "cat food amount", "cat portion", "cat feeding amount", "how much food cat"],
    "question": "How much food should I give my cat each day?",
    "answer": "An average adult cat needs about 200-300 kcal per day depending on size and activity. Use the pack feeding guide and adjust based on body condition — ribs should be just feelable. Wet food (pouches/cans) increases water intake which is important for kidney health. Avoid leaving dry food out all day for overweight cats. Always ensure fresh water is available.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "dog-add007", "topic": "Dog grooming basics",
    "species": "dog", "priority": 2,
    "keywords": ["dog grooming", "dog bath", "dog brush", "dog coat care", "brushing dog", "bathing dog"],
    "question": "How often should I groom and bathe my dog?",
    "answer": "Grooming frequency depends on coat type. Short coats need brushing once a week and bathing every 4-8 weeks. Long or double coats may need daily brushing to prevent mats and bathing every 3-4 weeks. Use dog-specific shampoo — human shampoo disrupts the skin pH. Brush before bathing to remove loose fur. Check ears for odour or debris weekly. Trim nails monthly or when you hear clicking on the floor. Regular grooming is also a good time to check for lumps, skin problems, ticks and fleas.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "cat-add007", "topic": "Cat grooming basics",
    "species": "cat", "priority": 2,
    "keywords": ["cat grooming", "cat brush", "cat coat care", "brushing cat", "bathing cat"],
    "question": "Do I need to groom my cat?",
    "answer": "Most cats groom themselves well but benefit from regular brushing. Short-haired cats benefit from weekly brushing; long-haired cats (Persians, Ragdolls) need daily brushing to prevent mats and reduce hairballs. Brush in the direction of hair growth. Cats rarely need baths unless they cannot groom themselves (older, obese, or after getting into something dirty). Check ears weekly. Trim nails every 2-3 weeks — use cat nail clippers and avoid cutting into the quick (pink part).",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
  {
    "id": "both-add006", "topic": "Pet travel",
    "species": "both", "priority": 1,
    "keywords": ["pet travel", "travelling with pet", "car journey pet", "pet car sick", "long journey pet"],
    "question": "How do I travel safely with my pet?",
    "answer": "For cars: use a secure carrier or harness-to-seatbelt for dogs; cats should always travel in a carrier. Never leave pets in a parked car in warm weather — temperatures rise rapidly and can be fatal. For long journeys: bring food, water, and a familiar blanket. For international travel: check vaccination, microchip and passport/health certificate requirements well in advance (at least 3-4 months). Some pets are prone to travel sickness — ask your vet about anti-nausea medication if needed.",
    "source": "Draft", "reviewed_on": None, "reviewer": "Pending veterinary review"
  },
]

added = 0
for entry in NEW_ENTRIES:
    if entry["id"] not in existing_ids:
        kb.append(entry)
        existing_ids.add(entry["id"])
        added += 1
        print(f"  Added: {entry['id']} - {entry['topic']}")
    else:
        print(f"  Skip (exists): {entry['id']}")

with open(KB_PATH, "w", encoding="utf-8") as f:
    json.dump(kb, f, indent=1, ensure_ascii=False)

print(f"\nDone. Added {added} new entries. Total KB: {len(kb)}")
