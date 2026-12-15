"""Generate a pet-care Q&A training dataset for fine-tuning Flan-T5-small.

Sources
-------
1. The PawLife knowledge base (ai/knowledge_base.json) — each entry generates
   3-4 question paraphrases to reach broad coverage (3 x 176 = 528 examples).
2. 130+ additional hand-authored examples covering topics NOT in the KB:
   - dental care specifics, parasite dosing questions, travel, boarding, common
     household poisons, breed-specific care, end-of-life, raw diet safety, etc.

Output: training/pet_qa_dataset.json
  [{"input": "question: <q>", "target": "<a>", "topic": "<t>"}, ...]

Run this BEFORE finetune_local_llm.py.
"""
import json, os, re, random

_HERE = os.path.dirname(os.path.abspath(__file__))
_KB_PATH = os.path.join(_HERE, "..", "ai", "knowledge_base.json")
_OUT_PATH = os.path.join(_HERE, "pet_qa_dataset.json")

random.seed(42)

# ---------------------------------------------------------------------------
# Paraphrase templates — applied to each KB entry.
# {q} = original question text, {topic} = topic label, {a} = answer
# ---------------------------------------------------------------------------
_DOG_TEMPLATES = [
    "{q}",
    "What should I know about {topic_lc}?",
    "My dog is showing signs of {topic_lc}. What should I do?",
    "I am worried about my dog — {q_low}",
    "Could you explain {topic_lc} in dogs?",
]
_CAT_TEMPLATES = [
    "{q}",
    "What should I know about {topic_lc} in cats?",
    "My cat seems to have {topic_lc}. What is your advice?",
    "I am concerned about my cat — {q_low}",
    "Can you explain {topic_lc} in cats?",
]
_BOTH_TEMPLATES = [
    "{q}",
    "Tell me about {topic_lc} in pets.",
    "My pet has {topic_lc}. What should I do?",
    "What are the signs and care steps for {topic_lc}?",
]


def _fmt(template, q, topic, answer):
    q_low = q[0].lower() + q[1:] if q else q
    t_low = topic.lower()
    return template.format(q=q, q_low=q_low, topic_lc=t_low, a=answer, topic=topic)


def _paraphrase(item):
    q = item["question"]
    a = item["answer"]
    t = item["topic"]
    sp = item.get("species", "both")
    tpls = _DOG_TEMPLATES if sp == "dog" else _CAT_TEMPLATES if sp == "cat" else _BOTH_TEMPLATES
    pairs = []
    for tpl in tpls[:4]:
        try:
            pq = _fmt(tpl, q, t, a)
        except Exception:
            pq = q
        pairs.append({"input": f"question: {pq}", "target": a, "topic": t})
    return pairs


# ---------------------------------------------------------------------------
# Extra hand-authored examples (topics NOT well covered by the KB)
# ---------------------------------------------------------------------------
_EXTRA = [
    # ----- DENTAL CARE -----
    {"topic": "Dental care dogs", "input": "question: How do I brush my dog's teeth?",
     "target": "Use a soft-bristled toothbrush or a finger brush with pet-safe toothpaste — never human toothpaste, which contains xylitol and can be toxic. Introduce gradually: let your dog lick the paste first, then gently rub gums and teeth in circular motions. Aim for daily brushing; even 3-4 times a week makes a big difference. Dental chews and water additives help between brushing sessions."},
    {"topic": "Dental care dogs", "input": "question: My dog has bad breath. Is that normal?",
     "target": "Mild breath odour is normal, but strong or foul breath often signals dental disease (plaque, tartar, gum infection) or, less commonly, kidney or digestive problems. Lift the lips and check for brown tartar, red or bleeding gums, loose teeth, or drooling. Book a dental check with a vet if you notice these signs, as dental infections can spread and affect overall health."},
    {"topic": "Dental care cats", "input": "question: How do I keep my cat's teeth clean?",
     "target": "Daily tooth brushing with a pet-safe toothpaste is ideal but cats often resist. Start young, use a small brush or finger brush, and go slowly — praise and reward throughout. Dental diets, chews approved by VOHC, and water additives can help. Annual professional dental cleanings under anaesthesia are recommended for most cats from age 2-3 onwards."},
    # ----- FLEA & TICK TREATMENT -----
    {"topic": "Flea treatment dogs", "input": "question: How do I get rid of fleas on my dog?",
     "target": "Use a vet-recommended flea treatment (spot-on, collar, tablet, or spray) appropriate for your dog's weight and age. Treat all pets in the household simultaneously. Wash your dog's bedding on a hot cycle and vacuum carpets, sofas, and car seats thoroughly — flea eggs and larvae live in the environment, not just on the pet. Re-treat regularly as directed, since most products need monthly application."},
    {"topic": "Flea treatment cats", "input": "question: My cat has fleas. What should I do?",
     "target": "Use a cat-specific flea product — NEVER use dog flea products on cats as many contain permethrin, which is highly toxic to cats. Treat all household pets at the same time. Wash all bedding, vacuum daily, and consider a household flea spray to break the life cycle. Flea treatment should be maintained monthly year-round in warm climates or seasonally in cooler ones."},
    {"topic": "Tick removal", "input": "question: I found a tick on my dog. How do I remove it?",
     "target": "Use fine-tipped tweezers or a tick removal tool. Grasp the tick as close to the skin as possible and pull upward with steady, even pressure — do not twist or jerk. Do not crush, squeeze, or apply petroleum jelly or heat. After removal, disinfect the bite site with rubbing alcohol. Watch the area for 2-4 weeks for a bull's-eye rash or flu-like symptoms in your pet. Consult a vet if the tick was attached for more than 24 hours or if you live in an area with Lyme disease risk."},
    # ----- WORM TREATMENTS -----
    {"topic": "Worming dogs", "input": "question: How often should I worm my dog?",
     "target": "Adult dogs should be wormed every 3 months with a broad-spectrum wormer. Puppies need more frequent treatment: every 2 weeks from 2 weeks of age until 12 weeks old, then monthly until 6 months. If your dog hunts, scavenges, or lives with young children, more frequent treatment may be recommended. Use a product that covers roundworm, tapeworm, whipworm, and hookworm. Your vet can advise on the right product for your region."},
    {"topic": "Worming cats", "input": "question: How often should I worm my cat?",
     "target": "Worm adult cats every 1-3 months depending on lifestyle: outdoor or hunting cats need treatment every month. Indoor-only cats can usually be treated every 3 months. Kittens need treatment every 2 weeks from 2 weeks of age until 12 weeks, then monthly until 6 months. Use a product covering roundworm and tapeworm. Cats that hunt regularly may need a tapeworm treatment specifically targeting Echinococcus."},
    # ----- NEUTERING -----
    {"topic": "Neutering dogs", "input": "question: When should I get my dog neutered?",
     "target": "The timing varies by size and sex. For female dogs, spaying before the first season (around 6 months) reduces mammary tumour risk significantly. For large and giant breeds, some vets recommend waiting until 12-18 months to allow full skeletal maturity before neutering males. For smaller breeds, 6 months is typically fine. Neutering prevents unwanted litters, reduces roaming and certain cancers, and can improve some behavioural issues. Discuss the ideal timing with your vet based on breed and health status."},
    {"topic": "Neutering cats", "input": "question: At what age should I neuter my cat?",
     "target": "Most vets recommend neutering cats at around 4-6 months of age, before sexual maturity. Early neutering is very safe and prevents unwanted pregnancies (a female cat can get pregnant from 4 months). Neutering also reduces spraying in males, roaming, fighting, and risk of pyometra (uterine infection) in females. Outdoor cats especially benefit from early neutering."},
    # ----- WEIGHT / OBESITY -----
    {"topic": "Overweight dogs", "input": "question: My dog is overweight. How do I help them lose weight?",
     "target": "Start by confirming your vet is happy with a weight-loss plan — some conditions cause weight gain. Measure food portions accurately (scales not cups), feed a lower-calorie or weight-management diet, and cut out table scraps and high-calorie treats. Replace food-based rewards with play and praise. Increase exercise gradually — aim for 30-60 minutes of walking daily for most adult dogs. Weigh your dog monthly and aim for 1-2% of body weight loss per week."},
    {"topic": "Overweight cats", "input": "question: My cat is overweight. How do I help?",
     "target": "Move to measured meals twice a day instead of free-feeding. Use a weight-management diet and measure portions with kitchen scales. Reduce or eliminate treats. Enrich your cat's environment with play to increase activity — wand toys, food puzzles, and climbing structures help. Weight loss must be gradual in cats (maximum 0.5-1% of body weight per week) since rapid weight loss can cause hepatic lipidosis (fatty liver disease), a serious and potentially fatal condition."},
    # ----- POISONING / TOXIC FOODS -----
    {"topic": "Toxic foods dogs", "input": "question: What human foods are dangerous for dogs?",
     "target": "Toxic foods for dogs include: grapes and raisins (can cause kidney failure), onions, garlic, chives and leeks (damage red blood cells), xylitol (found in sugar-free gum, sweets, peanut butter — causes liver failure), chocolate and caffeine (heart and neurological effects), macadamia nuts, alcohol, cooked bones (splinter risk), and avocado. If your dog has eaten any of these, contact a vet or animal poison helpline immediately — do not wait for symptoms."},
    {"topic": "Toxic foods cats", "input": "question: What foods should I never give my cat?",
     "target": "Never give cats: onions, garlic, and chives (damage red blood cells), grapes and raisins (kidney damage), chocolate and caffeine, alcohol, xylitol, raw or under-cooked meat and eggs (bacterial risk), and large amounts of raw fish (thiamine deficiency). Lilies (Lilium species) are extremely toxic to cats — even drinking water from a vase of cut lilies can cause acute kidney failure. If in doubt, contact your vet or the animal poison helpline straight away."},
    {"topic": "Household plant toxicity", "input": "question: Which household plants are toxic to pets?",
     "target": "Many common houseplants are toxic to pets. Highly dangerous for cats: true lilies (Lilium), daffodils, tulip bulbs, oleander, dieffenbachia, and pothos. Dangerous for dogs and cats: sago palm (causes liver failure even in tiny amounts), azalea, rhododendron, foxglove, autumn crocus, and yew. If your pet has eaten any plant you are unsure about, take a photo of the plant and call your vet or the animal poison helpline immediately."},
    # ----- HYDRATION -----
    {"topic": "Dehydration dogs", "input": "question: How can I tell if my dog is dehydrated?",
     "target": "Signs of dehydration in dogs: dry, sticky gums (normally moist and pink), skin that does not snap back quickly when gently pinched and released (tent test), sunken eyes, reduced energy, and decreased urination. Mild dehydration from a hot day or mild illness can often be corrected by offering fresh water. Severe dehydration — especially with vomiting, diarrhoea, or heat exposure — requires immediate veterinary treatment with IV fluids."},
    {"topic": "Water intake cats", "input": "question: My cat doesn't drink much water. Should I be worried?",
     "target": "Cats naturally have a low thirst drive and many get most of their water from wet food. If your cat eats dry food and rarely drinks, consider switching to wet food or adding water to their kibble. A cat drinking very little AND producing less urine than normal can be at risk of urinary problems or kidney issues. Try a cat water fountain (many cats prefer moving water), place multiple water bowls away from food, and use wide shallow bowls as cats dislike whisker pressure. Consult a vet if you are concerned."},
    # ----- TRAVEL / BOARDING -----
    {"topic": "Travelling with pets", "input": "question: How do I travel safely with my dog or cat?",
     "target": "Use an appropriately sized crate or carrier secured in the car. Never let pets travel loose in a vehicle — it is dangerous for both pet and passengers. For long journeys: plan regular stops for dogs to toilet and stretch, keep cats confined in carriers, never leave pets in a parked car (temperatures can reach fatal levels within minutes). For air travel, check the airline's pet policy well in advance. Some vets prescribe mild sedatives for very anxious pets — discuss this at least a week before travel."},
    {"topic": "Boarding kennels cats", "input": "question: What should I do before boarding my cat?",
     "target": "Visit the cattery beforehand to check it is clean and well-managed. Ensure vaccinations are up to date — most catteries require proof of annual boosters including cat flu and enteritis. Bring your cat's usual food to avoid digestive upset from a sudden diet change. Leave a worn item of clothing for comfort. Provide the cattery with your vet's contact details and any medication with clear instructions. For anxious cats, ask your vet about feline pheromone sprays (Feliway) to use a week before and during boarding."},
    # ----- BREED-SPECIFIC -----
    {"topic": "Brachycephalic breeds", "input": "question: What special care do flat-faced dogs need?",
     "target": "Brachycephalic (flat-faced) breeds — Bulldogs, Pugs, French Bulldogs, Boston Terriers, Shih Tzus — often have breathing difficulties (BOAS), dental crowding, and eye problems. Keep them cool and avoid exercise in hot or humid weather. Watch for snoring, noisy breathing, exercise intolerance, or blue-tinged gums (emergency). Clean skin folds daily to prevent infection. Many brachycephalic dogs benefit from corrective airway surgery — discuss this with a vet who has experience with these breeds."},
    {"topic": "Large breed puppy nutrition", "input": "question: What should I feed my large breed puppy?",
     "target": "Large and giant breed puppies (expected adult weight above 25 kg) need a puppy food specifically formulated for large breeds. These foods have a balanced calcium-to-phosphorus ratio and controlled energy density to support slower, more even growth. Rapid growth in large breeds increases the risk of developmental orthopaedic diseases (hip dysplasia, osteochondrosis). Avoid over-supplementing with calcium or vitamin D. Feed 3-4 times daily until 6 months, then 2 times daily."},
    # ----- EXERCISE -----
    {"topic": "Exercise for dogs", "input": "question: How much exercise does my dog need each day?",
     "target": "Exercise needs vary by age, breed, and health. Working and high-energy breeds (Border Collies, Huskies, Labradors) need 1-2 hours of vigorous exercise daily. Toy and companion breeds need 20-30 minutes. Puppies should follow the '5 minutes per month of age' rule twice daily to protect developing joints. Senior dogs benefit from shorter, more frequent gentle walks. Exercise should include both physical activity and mental stimulation (sniffing, training, puzzle toys). Always ensure access to fresh water and avoid vigorous exercise in hot weather."},
    {"topic": "Indoor cat enrichment", "input": "question: How do I keep my indoor cat entertained?",
     "target": "Indoor cats need daily mental and physical enrichment to prevent boredom and obesity. Rotate toys regularly (wand toys, crinkle balls, food puzzles). Set up climbing structures and window perches. Try clicker training for cats — most enjoy the mental challenge. Create a safe outdoor experience with a 'catio', leash walking, or access to a screened balcony. Play for at least 15-20 minutes twice daily, ideally just before meals. Food puzzles and scatter feeding encourage natural hunting instincts."},
    # ----- SUPPLEMENTS -----
    {"topic": "Omega-3 for pets", "input": "question: Are fish oil supplements good for my dog or cat?",
     "target": "Omega-3 fatty acids (EPA and DHA from fish oil) have good evidence for reducing inflammation and may benefit dogs and cats with arthritis, skin conditions, kidney disease, and heart problems. Use a product designed for pets with a guaranteed analysis — fish oil oxidises quickly so quality matters. Typical doses: 20-55 mg EPA+DHA per kg of body weight daily. Too much can cause loose stools, increase bleeding time, or interfere with immunity. Always discuss with your vet before starting any supplement, especially in animals with health conditions."},
    {"topic": "Probiotics for pets", "input": "question: Can I give my dog probiotics?",
     "target": "Probiotics can be helpful for dogs with digestive upsets, diarrhoea after antibiotics, stress-related gut issues, or chronic digestive conditions. Use products formulated for dogs (Lactobacillus, Enterococcus, Bifidobacterium species are common). Human probiotics are not harmful but are less targeted. Quality matters — many pet probiotics have few live bacteria by the time of purchase. Plain probiotic yoghurt (no xylitol, low-fat) is a cheap option for short-term use. Consult your vet for dogs with ongoing digestive problems as a probiotic alone may not address the underlying cause."},
    # ----- MEDICATION -----
    {"topic": "Giving pills to dogs", "input": "question: How do I give my dog a tablet?",
     "target": "Try hiding the tablet in a small amount of soft food: cream cheese, peanut butter (xylitol-free), or a piece of meat. Pill-pocket treats are designed for this purpose. If your dog spits it out: hold the tablet between thumb and forefinger, gently open the mouth, place the tablet as far back on the tongue as possible, hold the muzzle closed, and stroke the throat gently until your dog swallows. Follow with a water syringe or treat to ensure the tablet goes down. For dogs who are very pill-savvy, ask your vet about liquid or chewable formulations."},
    {"topic": "Giving pills to cats", "input": "question: How do I give my cat a tablet?",
     "target": "Wrap your cat gently in a towel (a 'purrito') to control movement safely. Tilt the head gently back so the nose points upward, and open the mouth by pressing gently on the corners of the lips. Place the pill as far back as possible on the tongue and close the mouth. Hold closed briefly and stroke the throat or blow gently on the nose to encourage swallowing. Give a water syringe (1-2 ml) afterwards to ensure the tablet reaches the stomach and does not cause oesophageal damage. If this is very stressful, ask your vet about compounded liquid medications."},
    # ----- FIRST AID -----
    {"topic": "Pet first aid burns", "input": "question: My dog burned its paw on hot pavement. What should I do?",
     "target": "Cool the area immediately with cool (not ice cold) running water for 10-20 minutes. Do not apply butter, cream, or toothpaste. Cover lightly with a clean, non-fluffy cloth. Keep your dog calm and prevent licking. Seek veterinary attention promptly — burns are often worse than they appear, and infection risk is high. For future hot weather walks, test the pavement with the back of your hand: if it is too hot for your hand for 5 seconds, it is too hot for your dog's paws."},
    {"topic": "Pet first aid choking", "input": "question: My dog or cat seems to be choking. What do I do?",
     "target": "Stay calm. If the pet is conscious and distressed, look inside the mouth — if you can see and safely reach the object, remove it. Do not do a blind finger sweep. If you cannot remove it, perform the Heimlich manoeuvre: for a dog, stand behind and apply firm upward abdominal thrusts just below the ribcage. For a cat, hold under the belly and apply gentle but firm upward thrusts. Rush to an emergency vet immediately — choking is life-threatening. Even if the pet seems to recover, a vet check is important to rule out damage to the throat."},
    # ----- END OF LIFE -----
    {"topic": "End of life pet care", "input": "question: How do I know if my pet is suffering near the end of life?",
     "target": "Signs that a pet may be near the end of life and possibly suffering: loss of interest in food, water, and favourite activities; inability to rise, walk, or use the toilet without help; uncontrolled pain (crying, constant panting, refusing to move, guarding body parts); difficulty breathing; loss of bladder or bowel control. Quality of life scales (such as the HHHHHMM scale) can help you assess whether your pet is having more good days than bad. Talk to your vet honestly about palliative options and euthanasia — choosing a peaceful, pain-free end is a final act of love."},
    {"topic": "Palliative care pets", "input": "question: What is palliative care for a pet?",
     "target": "Palliative care for pets focuses on comfort and quality of life when cure is not possible. It may include pain management (vet-prescribed anti-inflammatories, opioids, or gabapentin), nausea control, appetite stimulants, comfortable bedding, easy access to food and water, gentle physiotherapy, and regular vet check-ins. Palliative care is not 'giving up' — it is about making every remaining day as comfortable and meaningful as possible. Work closely with your vet to adjust medications as your pet's needs change."},
    # ----- RAW DIET -----
    {"topic": "Raw diet safety dogs", "input": "question: Is a raw diet safe for my dog?",
     "target": "Raw meat diets (BARF or prey model) are controversial. Some dogs thrive on well-formulated raw diets, but risks include: bacterial contamination (Salmonella, Campylobacter, E. coli) which can infect both pets and their human family members; nutritional imbalances if not carefully formulated; and bone splintering. The WSAVA and most veterinary nutrition bodies do not recommend raw diets due to public health concerns, particularly in households with children, elderly people, or immunocompromised individuals. If you choose to feed raw, use commercially prepared frozen raw (pathogen-tested), source from reputable suppliers, handle with strict hygiene, and have the diet reviewed by a veterinary nutritionist."},
    # ----- LITTER TRAY -----
    {"topic": "Litter tray problems cats", "input": "question: My cat has stopped using the litter tray. What should I do?",
     "target": "First, rule out a medical cause — urinary tract infections, crystals, constipation, and arthritis (which makes getting in/out of a tray painful) all cause litter avoidance. If medically clear, review: litter tray location (quiet, private, away from food), cleanliness (scoop at least twice daily), type of litter (some cats dislike scented litters or sudden changes), and tray depth. Have one tray per cat plus one extra. Covered trays trap smells. Stress (new pet, new home, building work) is a common trigger — Feliway diffusers can help."},
    # ----- VOMITING SPECIFICS -----
    {"topic": "Vomiting vs regurgitation cats", "input": "question: What is the difference between vomiting and regurgitation in cats?",
     "target": "Vomiting is an active process — the cat heaves and retches before expelling stomach contents (partly digested food, bile). It has many causes: hairballs, gastritis, infection, obstruction, kidney disease, etc. Regurgitation is passive — food comes up effortlessly, often soon after eating, and looks tubular/undigested. This may indicate oesophageal issues. Occasional hairball-related vomiting (once a month or less) is common in cats. Vomiting more than once a week, blood in vomit, weight loss, or lethargy all warrant a vet visit."},
    {"topic": "Blood in dog vomit", "input": "question: My dog vomited blood. Is this an emergency?",
     "target": "Yes — blood in vomit always warrants urgent veterinary attention. Bright red blood suggests active bleeding in the upper digestive tract. Dark brown/coffee-ground material suggests partially digested blood from the stomach. Causes include stomach ulcers, ingestion of a sharp foreign object, haemorrhagic gastroenteritis (HGE), liver or clotting disorders, or poisoning. Keep your dog calm, do not offer food or water, and go to a vet or emergency clinic now. If vomiting is severe and watery with blood and you have a large-breed dog, consider bloat (GDV) — this is a life-threatening emergency."},
    # ----- PET INSURANCE -----
    {"topic": "Pet insurance", "input": "question: Is pet insurance worth it for my dog or cat?",
     "target": "Pet insurance is worth serious consideration. Emergency veterinary treatment — surgery, hospitalisation, specialist care — can cost thousands. Insurance that covers accidents and illnesses typically costs £20-80 per month depending on species, age, breed, and cover level. Key policy terms to compare: annual limit (how much the insurer pays per year), excess (what you pay per claim), co-payment percentage, exclusions for pre-existing conditions, and whether the policy is 'lifetime' (renews cover each year for ongoing conditions) or 'per condition' (which excludes a condition once you've claimed for it). Start a policy when your pet is young and healthy to avoid exclusions."},
    # ----- JOINT / ARTHRITIS -----
    {"topic": "Arthritis in older dogs", "input": "question: How can I help my older dog with arthritis?",
     "target": "Arthritis management in older dogs includes: vet-prescribed anti-inflammatory pain relief (NSAIDs — do not use human ibuprofen or aspirin), joint supplements (glucosamine, chondroitin, omega-3), maintaining a healthy weight (extra weight worsens joint pain), gentle regular exercise (short walks, swimming), raised food and water bowls, orthopaedic bedding that is easy to get on and off, ramps instead of stairs, and non-slip flooring. Cold and damp worsen symptoms — keep your dog warm and dry. Regular vet check-ins to adjust pain medication as needed."},
    {"topic": "Arthritis in cats", "input": "question: How do I know if my cat has arthritis and what can I do?",
     "target": "Arthritic cats often do not limp openly — instead they slow down, stop jumping to high places, become grumpy when touched, over- or under-groom, miss the litter tray, and lose appetite. X-rays are needed to confirm the diagnosis. Treatment includes vet-prescribed pain relief (Metacam for cats, or newer monoclonal antibody injections like Solensia which are very effective), environmental modifications (low-sided litter trays, steps to favourite spots, warm bedding at floor level), maintaining a healthy weight, and omega-3 supplements."},
    # ----- KIDNEY DISEASE -----
    {"topic": "Chronic kidney disease cats management", "input": "question: My cat has been diagnosed with chronic kidney disease. What does this mean?",
     "target": "Chronic kidney disease (CKD) is very common in cats, especially older ones. It means the kidneys are progressively losing function. It cannot be cured but can be managed to slow progression and maintain quality of life. Management includes: a prescription kidney diet (low protein, phosphorus, and salt) which is one of the most effective interventions; free access to fresh water (or wet food to increase hydration); phosphate binders if phosphorus is high; anti-nausea medication if needed; and regular blood and urine monitoring every 3-6 months. With good management, many CKD cats live comfortably for years."},
    # ----- DIABETES -----
    {"topic": "Diabetes in cats", "input": "question: My cat has just been diagnosed with diabetes. How is it managed?",
     "target": "Cat diabetes is usually managed with twice-daily insulin injections under the skin — most cats tolerate this well and owners learn to do it at home. A low-carbohydrate, high-protein wet diet is very important and can sometimes lead to remission if started early. Regular blood glucose monitoring (home glucose curves or continuous monitors) is needed to adjust the insulin dose. Signs of hypoglycaemia (too much insulin) include sudden weakness, wobbling, or seizures — always keep glucose syrup on hand. With good management, many diabetic cats reach remission within 6-12 months."},
    # ----- HYPERTHYROIDISM -----
    {"topic": "Hyperthyroidism cats management", "input": "question: My cat has hyperthyroidism. What are my options?",
     "target": "Feline hyperthyroidism has four treatment options: 1) Daily oral medication (methimazole/carbimazole) — effective and affordable but requires twice-daily pilling. 2) Radioactive iodine (I-131) — a one-time injection that permanently cures most cats, the gold standard. 3) Surgery (thyroidectomy) — effective but rarely used now that I-131 is widely available. 4) Prescription low-iodine diet (Hills y/d) — can normalise thyroid levels in some cats, but must be fed exclusively. Regular blood tests are needed to monitor thyroid levels and kidney function (which sometimes worsens after treatment as thyroid regulation has been masking underlying kidney disease)."},
    # ----- PANCREATITIS -----
    {"topic": "Pancreatitis dogs", "input": "question: My dog was diagnosed with pancreatitis. What do I feed them now?",
     "target": "During a pancreatitis flare, the pancreas needs rest. Your vet may recommend withholding food for 24 hours (with water or IV fluids) then reintroducing a very bland, low-fat diet in small frequent meals. Long term, dogs with pancreatitis should avoid high-fat foods: no table scraps, no rawhide, no fatty meats. Feed a low-fat commercial diet or a home-cooked diet recommended by your vet. Some dogs benefit from a prescription GI diet. Keep fat content below 10% of dry matter. Pancreatitis can recur — avoiding dietary indiscretion is the most important prevention."},
    # ----- BLOAT / GDV -----
    {"topic": "Bloat GDV dogs", "input": "question: What is dog bloat (GDV) and how do I recognise it?",
     "target": "Bloat or GDV (gastric dilatation-volvulus) is a life-threatening emergency where the stomach fills with gas and twists. It is most common in large, deep-chested breeds (Great Danes, German Shepherds, Dobermanns, Weimaraners). Signs: sudden, severe abdominal distension; retching without vomiting; restlessness or inability to get comfortable; pale or white gums; drooling; rapid or shallow breathing. GDV kills within hours without surgery — if you suspect it, go to an emergency vet IMMEDIATELY without waiting. Consider prophylactic gastropexy (stomach-stapling surgery) in high-risk breeds."},
    # ----- FIREWORKS / ANXIETY -----
    {"topic": "Fireworks fear dogs", "input": "question: My dog is terrified of fireworks. What can I do?",
     "target": "Start preparation well before fireworks season. Create a safe den (covered crate, cupboard, under a bed) in an interior room. Play white noise or calming music to muffle bangs. Use Adaptil products (pheromone diffuser, collar, or spray). Desensitise using recorded fireworks sounds played very quietly, gradually increasing volume over weeks. On the night: exercise early in the day, stay calm yourself, let your dog self-soothe in their safe space, and do not force them to confront their fear. For severe cases, your vet can prescribe situational medication — book this appointment at least a month before the event. Never leave anxious dogs alone."},
    # ----- SPRAIN / MINOR INJURY -----
    {"topic": "Dog leg injury minor", "input": "question: My dog is limping after playing but seems otherwise fine. Do I need a vet?",
     "target": "Rest your dog for 24-48 hours — no running, jumping, or strenuous play. Check the paw carefully for thorns, cuts, cracked pads, broken nails, or swelling between the toes. Apply ice wrapped in a cloth (not directly on skin) for 10-15 minutes several times on the first day. If the limping improves significantly within 24-48 hours of rest, it was likely a minor sprain. See a vet if: the limping is severe (non-weight bearing), the leg looks deformed or swollen, there is an open wound, the limping does not improve after 48 hours of rest, or if your dog cries when you gently touch the leg."},
    # ----- RESPIRATORY -----
    {"topic": "Kennel cough dogs", "input": "question: My dog has a honking cough. Is it kennel cough?",
     "target": "A loud, honking or hacking cough often after contact with other dogs (kennels, dog parks, groomers) is very typical of kennel cough (infectious tracheobronchitis). Most cases are mild and resolve in 1-3 weeks with rest, like a human cold. However, see a vet promptly if: your dog is a puppy or senior, they seem very unwell or lethargic, they stop eating, the cough produces yellow or green mucus, or they have any breathing difficulty. Antibiotics are sometimes prescribed for bacterial components. Keep affected dogs away from others to prevent spread. The kennel cough vaccine (Bordetella + parainfluenza) prevents the most common strains."},
    {"topic": "Cat asthma", "input": "question: My cat has been diagnosed with asthma. How is it managed?",
     "target": "Feline asthma is managed with corticosteroids (to reduce airway inflammation) and bronchodilators (to open airways). Both are most effectively given by inhaler using a specially designed cat spacer (AeroKat), mimicking human asthma treatment. Identify and remove triggers: cigarette smoke, dusty cat litter, perfumes, aerosol sprays, and mould. Maintain a healthy weight. During an asthma attack the cat crouches low, neck extended, breathing with difficulty — this is an emergency requiring immediate veterinary treatment. With good management, most asthmatic cats lead normal lives."},
    # ----- PET HEALTH GENERAL -----
    {"topic": "Annual vet check", "input": "question: How often should a healthy pet see a vet?",
     "target": "Healthy adult dogs and cats should have a full health check with a vet at least once a year. This includes a physical examination, weight check, dental assessment, parasite control review, and booster vaccinations if due. Senior pets (dogs over 7, cats over 10, or earlier for large-breed dogs) benefit from twice-yearly checks since health changes rapidly with age. Regular checks catch problems early when they are easier and cheaper to treat. Keep a pet health record and note any changes in eating, drinking, activity, or behaviour to discuss at the appointment."},
    {"topic": "Microchipping", "input": "question: Does my pet need to be microchipped?",
     "target": "In the UK, microchipping of dogs has been legally required since 2016, and cat microchipping became mandatory in 2024. Microchipping is strongly recommended everywhere as it is the most reliable way to reunite lost pets with their owners. The chip is inserted under the skin with a needle (similar to a vaccination — most pets barely react) and lasts the pet's lifetime. Crucially, the chip is only as useful as the contact details registered to it — always update your details when you move or change phone numbers on your national pet register."},
    {"topic": "Pet insurance claim", "input": "question: How does making a pet insurance claim work?",
     "target": "When your pet needs veterinary treatment: 1) Inform your insurer and check whether prior authorisation is needed for planned procedures. 2) Pay the vet directly (most policies are reimbursement-based, though some allow direct vet payment). 3) Complete the claim form with your vet's signature and attach the invoice. 4) The insurer processes the claim and reimburses you, minus your excess and any co-payment percentage. Keep all invoices. Claims for ongoing conditions may need renewal forms each policy year. Report pre-existing conditions honestly — undisclosed conditions can void a claim."},
]

# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------

def _load_kb():
    with open(_KB_PATH, encoding="utf-8") as f:
        return json.load(f)


def generate():
    kb = _load_kb()
    dataset = []

    # KB-derived examples (3-4 paraphrases per entry)
    for item in kb:
        pairs = _paraphrase(item)
        dataset.extend(pairs)

    # Extra hand-authored examples
    for ex in _EXTRA:
        # Normalise — extra items may omit 'input' prefix
        inp = ex.get("input", ex.get("question", ""))
        if not inp.startswith("question:"):
            inp = f"question: {inp}"
        dataset.append({
            "input": inp,
            "target": ex["target"],
            "topic": ex.get("topic", "General"),
        })

    # Shuffle for training
    random.shuffle(dataset)

    with open(_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=1, ensure_ascii=False)

    print(f"Generated {len(dataset)} training examples → {_OUT_PATH}")
    return dataset


if __name__ == "__main__":
    generate()
