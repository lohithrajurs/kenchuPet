import os, sqlite3, datetime as dt
from functools import wraps
from flask import Flask, g, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-me-in-production")
DB = os.path.join(os.path.dirname(__file__), "pawlife.db")
PET_TYPES = ["Dog", "Cat", "Horse", "Cattle", "Sheep", "Goat", "Pig", "Rabbit", "Chicken", "Duck", "Other domestic animal"]
CANINE_BLOOD_TYPES = ["DEA 1.1 negative", "DEA 1.1 positive", "Unknown"]
FELINE_BLOOD_TYPES = ["A", "B", "AB", "Unknown"]
VETS = ["Dr. Meera Rao (General)", "Dr. Karan Shah (Surgery)", "Dr. Anita Das (Nutrition)"]
SLOTS = ["10:00", "11:00", "16:00", "17:00"]
SYMPTOMS = ["Limping", "Not eating", "Vomiting", "Skin itching", "Pre-donation check", "Other"]
PET_CARERS = ["Puneeth", "Lohith", "Ajay"]
PET_CARE_SERVICES = ["Dog washing", "Dog training", "Dog walk care"]
POINTS_PER_DONATION = 50

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, name TEXT, email TEXT UNIQUE, pw TEXT, points INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS dogs(id INTEGER PRIMARY KEY, user_id INTEGER, pet_type TEXT DEFAULT 'Dog', name TEXT, breed TEXT, age INTEGER, weight REAL,
  blood TEXT, vaccinated INTEGER, healthy INTEGER, last_donation TEXT, donor INTEGER DEFAULT 1, vet_cleared INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS requests(id INTEGER PRIMARY KEY, user_id INTEGER, blood TEXT, urgency TEXT, city TEXT, clinic TEXT,
  note TEXT, status TEXT DEFAULT 'open', created TEXT, pet_type TEXT DEFAULT 'Dog');
CREATE TABLE IF NOT EXISTS responses(id INTEGER PRIMARY KEY, request_id INTEGER, dog_id INTEGER, status TEXT DEFAULT 'offered');
CREATE TABLE IF NOT EXISTS appointments(id INTEGER PRIMARY KEY, user_id INTEGER, dog_id INTEGER, vet TEXT, day TEXT, slot TEXT, symptoms TEXT, appointment_type TEXT DEFAULT 'vet');
CREATE TABLE IF NOT EXISTS products(id INTEGER PRIMARY KEY, name TEXT, category TEXT, price INTEGER, info TEXT, rx INTEGER DEFAULT 0, image TEXT);
CREATE TABLE IF NOT EXISTS orders(id INTEGER PRIMARY KEY, user_id INTEGER, total INTEGER, discount INTEGER, address TEXT, city TEXT, payment_method TEXT DEFAULT 'Cash on Delivery', status TEXT DEFAULT 'pending', created TEXT);
"""
SEED = [("Chicken & Veg Adult Dog Food 5kg", "Dog Food", 1299, "Balanced daily nutrition for active adults", 0, "https://images.unsplash.com/photo-1589927986089-35812388d1f4?auto=format&fit=crop&w=900&q=80"),
        ("Salmon Puppy Kibble 3kg", "Dog Food", 1099, "Protein-rich meals for growing pups", 0, "https://images.unsplash.com/photo-1511690743698-d9d85f2fbf38?auto=format&fit=crop&w=900&q=80"),
        ("Sensitive Stomach Grain-Free Mix", "Dog Food", 1399, "Gentle on digestion and allergies", 0, "https://images.unsplash.com/photo-1542838132-92c53300491e?auto=format&fit=crop&w=900&q=80"),
        ("Paw & Skin Care Lotion", "Dog Care", 549, "Soothes paws and dry skin", 0, "https://images.unsplash.com/photo-1571781926291-c477ebfd024b?auto=format&fit=crop&w=900&q=80"),
        ("Tick Shield Collar", "Dog Care", 699, "Long-lasting protection for walks", 0, "https://images.unsplash.com/photo-1582719478250-c89cae4dc85b?auto=format&fit=crop&w=900&q=80"),
        ("Dental Care Chews", "Dog Care", 599, "Helps clean teeth and freshen breath", 0, "https://images.unsplash.com/photo-1556228578-8c89e6adf883?auto=format&fit=crop&w=900&q=80"),
        ("Rubber Bone Chew", "Dog Toys", 399, "Tough chew for strong teething dogs", 0, "https://images.unsplash.com/photo-1611078489935-0c2f3f1a4b3a?auto=format&fit=crop&w=900&q=80"),
        ("Squeaky Plush Bunny", "Dog Toys", 449, "Soft, fun, and perfect for fetch", 0, "https://images.unsplash.com/photo-1601758228041-f3b2795255f1?auto=format&fit=crop&w=900&q=80"),
        ("Tug Rope Set", "Dog Toys", 529, "Great for exercise and bonding", 0, "https://images.unsplash.com/photo-1543466835-00a7907e9de1?auto=format&fit=crop&w=900&q=80"),
        ("Fetch Ball Pack", "Dog Toys", 459, "Bright, durable, and easy to grab", 0, "https://images.unsplash.com/photo-1517849845537-4d257902454a?auto=format&fit=crop&w=900&q=80"),
        ("Puzzle Treat Dispenser", "Dog Toys", 699, "Keeps clever dogs busy indoors", 0, "https://images.unsplash.com/photo-1578301978693-85fa9c0320b9?auto=format&fit=crop&w=900&q=80"),
        ("Grooming Brush", "Dog Care", 499, "Removes loose fur with ease", 0, "https://images.unsplash.com/photo-1522335789203-aabd1fc54bc9?auto=format&fit=crop&w=900&q=80"),
        ("Ocean Fish Cat Food 2kg", "Cat Food", 1199, "Premium seafood recipe for active cats", 0, "https://images.unsplash.com/photo-1558788353-f76d92427f16?auto=format&fit=crop&w=900&q=80"),
        ("Chicken & Liver Cat Feast", "Cat Food", 1099, "High-protein servings for healthy growth", 0, "https://images.unsplash.com/photo-1532635241-17e820acc59f?auto=format&fit=crop&w=900&q=80"),
        ("Kitten Growth Dry Mix", "Cat Food", 1299, "Balanced nutrition for curious kittens", 0, "https://images.unsplash.com/photo-1543852786-1cf6624b9987?auto=format&fit=crop&w=900&q=80"),
        ("Calming Cat Shampoo", "Cat Care", 649, "Gently cleans and softens coat", 0, "https://images.unsplash.com/photo-1556228578-8c89e6adf883?auto=format&fit=crop&w=900&q=80"),
        ("Feline Dental Gel", "Cat Care", 589, "Supports fresher breath and healthy gums", 0, "https://images.unsplash.com/photo-1596462502278-27bfdc403348?auto=format&fit=crop&w=900&q=80"),
        ("Silky Coat Brush", "Cat Care", 479, "Smooths fur and reduces shedding", 0, "https://images.unsplash.com/photo-1528740561666-dc2479dc08ab?auto=format&fit=crop&w=900&q=80"),
        ("Feather Wand Toy", "Cat Toys", 349, "Interactive play for curious cats", 0, "https://images.unsplash.com/photo-1578301978693-85fa9c0320b9?auto=format&fit=crop&w=900&q=80"),
        ("Crinkle Tunnel Toy", "Cat Toys", 499, "Soft hide-and-seek play tunnel", 0, "https://images.unsplash.com/photo-1582719478250-c89cae4dc85b?auto=format&fit=crop&w=900&q=90"),
        ("Mouse Chase Ball Set", "Cat Toys", 429, "Lightweight balls for chasing and pouncing", 0, "https://images.unsplash.com/photo-1517849845537-4d257902454a?auto=format&fit=crop&w=900&q=80")]

def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB); g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(_):
    d = g.pop("db", None)
    if d: d.close()

def init_db():
    con = sqlite3.connect(DB)
    try:
        con.execute("ALTER TABLE products ADD COLUMN image TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        con.execute("ALTER TABLE dogs ADD COLUMN pet_type TEXT DEFAULT 'Dog'")
    except sqlite3.OperationalError:
        pass
    for table, column, definition in [
        ("dogs", "vet_cleared", "INTEGER DEFAULT 0"),
        ("requests", "pet_type", "TEXT DEFAULT 'Dog'"),
    ]:
        try:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        except sqlite3.OperationalError:
            pass
    for col in ["address", "city", "payment_method", "status"]:
        try:
            con.execute(f"ALTER TABLE orders ADD COLUMN {col} TEXT")
        except sqlite3.OperationalError:
            pass
    try:
        con.execute("ALTER TABLE appointments ADD COLUMN appointment_type TEXT DEFAULT 'vet'")
    except sqlite3.OperationalError:
        pass
    con.executescript(SCHEMA)
    existing = {row[0] for row in con.execute("SELECT name FROM products").fetchall()}
    for product in SEED:
        if product[0] not in existing:
            con.execute("INSERT INTO products(name,category,price,info,rx,image) VALUES(?,?,?,?,?,?)", product)
    con.commit(); con.close()

@app.before_request
def load_user():
    uid = session.get("uid")
    g.user = db().execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone() if uid else None

def login_required(f):
    @wraps(f)
    def w(*a, **k):
        if not g.user:
            flash("Please log in first."); return redirect(url_for("login"))
        return f(*a, **k)
    return w

def eligibility(d):
    return [("Veterinary clearance recorded (owner-reported)", bool(d["vet_cleared"]))]

def potential_donor(d): return all(ok for _, ok in eligibility(d))

def valid_blood_type(pet_type, blood):
    normalized_type = pet_type.strip().casefold()
    normalized_blood = blood.strip().casefold()
    if normalized_type == "dog":
        return normalized_blood in {value.casefold() for value in CANINE_BLOOD_TYPES}
    if normalized_type == "cat":
        return normalized_blood in {value.casefold() for value in FELINE_BLOOD_TYPES}
    return bool(normalized_blood) and normalized_blood != "unknown"

def blood_matches(donor, request_row):
    donor_type, request_type = donor["pet_type"].strip().casefold(), request_row["pet_type"].strip().casefold()
    donor_blood, request_blood = donor["blood"].strip().casefold(), request_row["blood"].strip().casefold()
    return donor_type == request_type and donor_blood != "unknown" and donor_blood == request_blood

@app.route("/")
def home():
    if g.user:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))

@app.route("/landing")
def landing():
    reqs = db().execute("SELECT * FROM requests WHERE status='open' ORDER BY id DESC LIMIT 3").fetchall()
    return render_template("home.html", reqs=reqs)

@app.route("/dashboard")
@login_required
def dashboard():
    mydogs = db().execute("SELECT * FROM dogs WHERE user_id=? ORDER BY id DESC", (g.user["id"],)).fetchall()
    open_reqs = db().execute("SELECT * FROM requests WHERE status='open' ORDER BY id DESC LIMIT 3").fetchall()
    appts = db().execute("SELECT appointments.*, dogs.name dog FROM appointments JOIN dogs ON dogs.id=dog_id WHERE appointments.user_id=? ORDER BY day DESC LIMIT 3", (g.user["id"],)).fetchall()
    # Last AI screening per pet for dashboard health cards
    last_screenings = {}
    try:
        rows = db().execute(
            "SELECT pet_id, status, predicted_category, model_score, created_at "
            "FROM ai_image_analyses WHERE user_id=? AND pet_id IS NOT NULL ORDER BY id DESC",
            (g.user["id"],)).fetchall()
        for row in rows:
            if int(row["pet_id"]) not in last_screenings:
                last_screenings[int(row["pet_id"])] = dict(row)
    except Exception:
        pass
    return render_template("dashboard.html", dogs=mydogs, reqs=open_reqs, appts=appts,
                           last_screenings=last_screenings)

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        f = request.form
        try:
            cur = db().execute("INSERT INTO users(name,email,pw) VALUES(?,?,?)",
                               (f["name"].strip(), f["email"].strip().lower(), generate_password_hash(f["password"])))
            db().commit(); session["uid"] = cur.lastrowid
            return redirect(url_for("dashboard"))
        except sqlite3.IntegrityError:
            flash("That email is already registered. Log in instead.")
    return render_template("auth.html", mode="register")

@app.route("/login", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        u = db().execute("SELECT * FROM users WHERE email=?", (request.form["email"].strip().lower(),)).fetchone()
        if u and check_password_hash(u["pw"], request.form["password"]):
            session["uid"] = u["id"]; return redirect(url_for("dashboard"))
        flash("Email or password is wrong.")
    return render_template("auth.html", mode="login")

@app.route("/logout")
def logout():
    session.clear(); return redirect(url_for("home"))

@app.route("/dogs", methods=["GET", "POST"])
@login_required
def dogs():
    if request.method == "POST":
        f = request.form
        pet_type = (f.get("pet_type") or "").strip()[:60]
        name, breed, blood = f.get("name", "").strip(), f.get("breed", "").strip(), f.get("blood", "").strip()[:100]
        try:
            age, weight = int(f["age"]), float(f["weight"])
            if not pet_type or not name or not breed or age < 0 or weight <= 0 or not valid_blood_type(pet_type, blood):
                raise ValueError
            donation_date = f.get("last_donation") or None
            if donation_date:
                dt.date.fromisoformat(donation_date)
        except (KeyError, TypeError, ValueError):
            flash("Check the pet details. Dogs and cats need a listed blood type; other species need a veterinarian-recorded type.")
            return redirect(url_for("dogs"))
        db().execute("INSERT INTO dogs(user_id,pet_type,name,breed,age,weight,blood,vaccinated,healthy,last_donation,vet_cleared) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                     (g.user["id"], pet_type, name, breed, age, weight, blood,
                      int("vaccinated" in f), int("healthy" in f), donation_date, int("vet_cleared" in f)))
        db().commit(); flash(f"{pet_type} added."); return redirect(url_for("dogs"))
    rows = db().execute("SELECT * FROM dogs WHERE user_id=?", (g.user["id"],)).fetchall()
    return render_template("dogs.html", dogs=[(d, eligibility(d), potential_donor(d)) for d in rows],
                           pet_types=PET_TYPES, canine_blood=CANINE_BLOOD_TYPES, feline_blood=FELINE_BLOOD_TYPES)

@app.post("/dogs/<int:pet_id>/delete")
@login_required
def delete_pet(pet_id):
    pet = db().execute("SELECT * FROM dogs WHERE id=? AND user_id=?", (pet_id, g.user["id"])).fetchone()
    if not pet:
        flash("Pet not found."); return redirect(url_for("dogs"))
    db().execute("DELETE FROM dogs WHERE id=?", (pet_id,))
    db().commit()
    flash(f"{pet['name']} has been removed.")
    return redirect(url_for("dogs"))


@app.route("/dogs/<int:pet_id>/edit", methods=["GET", "POST"])
@login_required
def edit_pet(pet_id):
    pet = db().execute("SELECT * FROM dogs WHERE id=? AND user_id=?", (pet_id, g.user["id"])).fetchone()
    if not pet:
        flash("Pet not found."); return redirect(url_for("dogs"))
    if request.method == "POST":
        f = request.form
        pet_type = (f.get("pet_type") or pet["pet_type"]).strip()[:60]
        name = f.get("name", pet["name"]).strip()
        breed = f.get("breed", pet["breed"]).strip()
        try:
            age = int(f.get("age", pet["age"]))
            weight = float(f.get("weight", pet["weight"]))
            blood = f.get("blood", pet["blood"]).strip()[:100]
            if not name or not breed or age < 0 or weight <= 0 or not valid_blood_type(pet_type, blood):
                raise ValueError
            donation_date = f.get("last_donation") or None
            if donation_date:
                dt.date.fromisoformat(donation_date)
        except (KeyError, TypeError, ValueError):
            flash("Check the pet details. Dogs and cats need a listed blood type.")
            return redirect(url_for("edit_pet", pet_id=pet_id))
        db().execute(
            "UPDATE dogs SET pet_type=?,name=?,breed=?,age=?,weight=?,blood=?,vaccinated=?,healthy=?,last_donation=?,vet_cleared=? WHERE id=?",
            (pet_type, name, breed, age, weight, blood,
             int("vaccinated" in f), int("healthy" in f), donation_date, int("vet_cleared" in f), pet_id))
        db().commit(); flash(f"{name} updated."); return redirect(url_for("dogs"))
    return render_template("dogs.html", dogs=[(d, eligibility(d), potential_donor(d))
                                              for d in db().execute("SELECT * FROM dogs WHERE user_id=?", (g.user["id"],)).fetchall()],
                           pet_types=PET_TYPES, canine_blood=CANINE_BLOOD_TYPES, feline_blood=FELINE_BLOOD_TYPES,
                           edit_pet=dict(pet))


@app.route("/requests", methods=["GET", "POST"])
def blood_requests():
    if request.method == "POST":
        if not g.user: return redirect(url_for("login"))
        f = request.form
        pet_type, blood = f.get("pet_type", "").strip()[:60], f.get("blood", "").strip()[:100]
        city, clinic = f.get("city", "").strip(), f.get("clinic", "").strip()
        if not pet_type or not valid_blood_type(pet_type, blood) or blood.casefold() == "unknown" or not city or not clinic:
            flash("Enter a species, a known blood type, city, and clinic. For species other than dogs and cats, use the type recorded by your veterinarian.")
            return redirect(url_for("blood_requests"))
        db().execute("INSERT INTO requests(user_id,pet_type,blood,urgency,city,clinic,note,created) VALUES(?,?,?,?,?,?,?,?)",
                     (g.user["id"], pet_type, blood, f.get("urgency", "Planned"), city, clinic,
                      f.get("note", "").strip(), dt.datetime.now().isoformat(timespec="minutes")))
        db().commit(); flash("Request posted."); return redirect(url_for("blood_requests"))
    mine = db().execute("SELECT * FROM dogs WHERE user_id=?", (g.user["id"],)).fetchall() if g.user else []
    out = []
    for r in db().execute("SELECT * FROM requests ORDER BY status='open' DESC, urgency='Urgent' DESC, id DESC").fetchall():
        matches = [d for d in mine if potential_donor(d) and blood_matches(d, r)]
        resp = db().execute("SELECT responses.*, dogs.name dog, dogs.user_id owner FROM responses JOIN dogs ON dogs.id=dog_id WHERE request_id=?", (r["id"],)).fetchall()
        out.append((r, matches, resp))
    return render_template("requests.html", items=out, pet_types=PET_TYPES,
                           canine_blood=CANINE_BLOOD_TYPES, feline_blood=FELINE_BLOOD_TYPES)

@app.post("/requests/<int:rid>/offer")
@login_required
def offer(rid):
    try:
        dog_id = int(request.form["dog_id"])
    except (KeyError, TypeError, ValueError):
        flash("Choose a valid pet before offering to donate.")
        return redirect(url_for("blood_requests"))
    d = db().execute("SELECT * FROM dogs WHERE id=? AND user_id=?", (dog_id, g.user["id"])).fetchone()
    blood_request = db().execute("SELECT * FROM requests WHERE id=? AND status='open'", (rid,)).fetchone()
    if d and blood_request and potential_donor(d) and blood_matches(d, blood_request):
        db().execute("INSERT INTO responses(request_id,dog_id) VALUES(?,?)", (rid, d["id"])); db().commit()
        flash("Thank you. The requester can now confirm your donation.")
    else:
        flash("This pet is not cleared or does not match the open request's species and blood type.")
    return redirect(url_for("blood_requests"))

@app.post("/responses/<int:resp_id>/confirm")
@login_required
def confirm(resp_id):
    r = db().execute(
        "SELECT responses.*, requests.user_id req_owner, requests.status request_status, "
        "requests.pet_type request_type, requests.blood request_blood, dogs.pet_type dog_type, "
        "dogs.blood dog_blood, dogs.vet_cleared "
        "FROM responses JOIN requests ON requests.id=request_id "
        "JOIN dogs ON dogs.id=responses.dog_id WHERE responses.id=?", (resp_id,)
    ).fetchone()
    compatible = r and r["dog_type"].strip().casefold() == r["request_type"].strip().casefold() \
        and r["dog_blood"].strip().casefold() != "unknown" \
        and r["dog_blood"].strip().casefold() == r["request_blood"].strip().casefold()
    if r and r["req_owner"] == g.user["id"] and r["status"] == "offered" \
            and r["request_status"] == "open" and potential_donor(r) and compatible:
        dog = db().execute("SELECT * FROM dogs WHERE id=?", (r["dog_id"],)).fetchone()
        db().execute("UPDATE responses SET status='donated' WHERE id=?", (resp_id,))
        db().execute("UPDATE requests SET status='fulfilled' WHERE id=?", (r["request_id"],))
        db().execute("UPDATE dogs SET last_donation=? WHERE id=?", (dt.date.today().isoformat(), dog["id"]))
        db().execute("UPDATE users SET points=points+? WHERE id=?", (POINTS_PER_DONATION, dog["user_id"]))
        db().commit(); flash("Donation confirmed and paw points awarded.")
    return redirect(url_for("blood_requests"))

@app.route("/consult", methods=["GET", "POST"])
@login_required
def consult():
    mydogs = db().execute("SELECT * FROM dogs WHERE user_id=?", (g.user["id"],)).fetchall()
    if request.method == "POST":
        f = request.form
        appt_type = f.get("appointment_type", "vet")
        if appt_type == "carer":
            provider = f.get("carer", PET_CARERS[0])
            notes = ", ".join(f.getlist("services"))
        else:
            provider = f.get("vet", VETS[0])
            notes = ", ".join(f.getlist("symptoms"))
        db().execute(
            "INSERT INTO appointments(user_id,dog_id,vet,day,slot,symptoms,appointment_type) VALUES(?,?,?,?,?,?,?)",
            (g.user["id"], f["dog_id"], provider, f["day"], f["slot"], notes, appt_type))
        db().commit()
        label = "Pet carer booking" if appt_type == "carer" else "Consultation"
        flash(f"{label} booked.")
        return redirect(url_for("consult"))
    appts = db().execute(
        "SELECT appointments.*, dogs.name dog FROM appointments JOIN dogs ON dogs.id=dog_id "
        "WHERE appointments.user_id=? ORDER BY day DESC", (g.user["id"],)).fetchall()
    return render_template("consult.html", dogs=mydogs, vets=VETS, slots=SLOTS, symptoms=SYMPTOMS,
                           carers=PET_CARERS, services=PET_CARE_SERVICES,
                           appts=appts, today=dt.date.today().isoformat())

@app.route("/shop")
def shop():
    cat = request.args.get("cat")
    q = "SELECT * FROM products" + (" WHERE category=?" if cat else "")
    items = db().execute(q, (cat,) if cat else ()).fetchall()
    return render_template("shop.html", items=items, cats=["Dog Food", "Dog Care", "Dog Toys", "Cat Food", "Cat Care", "Cat Toys"], cat=cat)

@app.post("/cart/add/<int:pid>")
def cart_add(pid):
    cart = session.get("cart", {}); cart[str(pid)] = cart.get(str(pid), 0) + 1
    session["cart"] = cart; flash("Added to cart."); return redirect(request.referrer or url_for("shop"))

def cart_rows():
    rows = []
    for pid, qty in session.get("cart", {}).items():
        p = db().execute("SELECT * FROM products WHERE id=?", (pid,)).fetchone()
        if p: rows.append((p, qty))
    return rows

@app.context_processor
def inject():
    return {"cart_count": sum(session.get("cart", {}).values())}

@app.route("/cart", methods=["GET", "POST"])
def cart():
    rows = cart_rows(); total = sum(p["price"] * q for p, q in rows)
    needs_rx = any(p["rx"] for p, _ in rows)
    has_consult = bool(g.user and db().execute("SELECT 1 FROM appointments WHERE user_id=?", (g.user["id"],)).fetchone())
    if request.method == "POST":
        if not g.user: return redirect(url_for("login"))
        if needs_rx and not has_consult:
            flash("Prescription items need a vet consultation first."); return redirect(url_for("consult"))
        address = request.form.get("address", "").strip()
        city = request.form.get("city", "").strip()
        payment_method = request.form.get("payment_method", "Cash on Delivery")
        if not address or not city:
            flash("Please add your full delivery address and city."); return redirect(url_for("cart"))
        discount = min(g.user["points"], total // 5) if "use_points" in request.form else 0
        db().execute("INSERT INTO orders(user_id,total,discount,address,city,payment_method,created) VALUES(?,?,?,?,?,?,?)",
                     (g.user["id"], total - discount, discount, address, city, payment_method, dt.datetime.now().isoformat(timespec="minutes")))
        db().execute("UPDATE users SET points=points-? WHERE id=?", (discount, g.user["id"])); db().commit()
        session["cart"] = {}; flash(f"Order placed for {city}. Payment method: {payment_method}. Delivery address saved.")
        return redirect(url_for("shop"))
    return render_template("cart.html", rows=rows, total=total, needs_rx=needs_rx, has_consult=has_consult)

init_db()
from ai_routes import init_ai
init_ai(app, DB, db)   # AI assistant + image screening (see ai_routes.py)
if __name__ == "__main__":
    app.run(debug=True)
