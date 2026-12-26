from flask import (
    Flask, render_template, request, jsonify,
    redirect, url_for, session, flash
)
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime, timedelta, timezone
from sqlalchemy import desc, func, inspect, text
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash

import os
import base64
from io import BytesIO
from math import ceil

import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from PIL import Image


# =========================================
# CONFIGURATION
# =========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

INPUT_DIM = 126
NUM_CLASSES = 37

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "checkpoint.pth"
)

CLASS_NAMES = [
    "Hello", "Goodbye", "ThankYou", "Please",
    "Yes", "No", "Maybe", "OK",
    "Help", "Water", "Food", "Bathroom",
    "Happy", "Sad", "Love", "Sorry",
    "Today", "Tomorrow", "Later", "Now",
    "What", "Where", "When", "How",
    "One", "Two", "Three", "Four", "Five",
    "Want", "Need", "Give", "Take",
    "Mother", "Father", "Family", "Friend"
]


# =========================================
# FLASK CONFIGURATION
# =========================================

app = Flask(__name__)

app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY",
    "sign-language-ai-development-secret-key"
)

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///sign_language.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)


# =========================================
# DATABASE MODELS
# =========================================

class User(db.Model):

    id = db.Column(db.Integer, primary_key=True)

    name = db.Column(db.String(100), nullable=False)

    email = db.Column(
        db.String(150),
        unique=True,
        nullable=False,
        index=True
    )

    password = db.Column(db.String(255), nullable=False)

    created_at = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc)
    )

    predictions = db.relationship(
        "Prediction",
        backref="user",
        lazy=True,
        cascade="all, delete-orphan"
    )

    activities = db.relationship(
        "Activity",
        backref="user",
        lazy=True,
        cascade="all, delete-orphan"
    )

    learning_progress = db.relationship(
        "LearningProgress",
        backref="user",
        lazy=True,
        cascade="all, delete-orphan"
    )


class Prediction(db.Model):

    id = db.Column(db.Integer, primary_key=True)

    label = db.Column(db.String(100), nullable=False)

    confidence = db.Column(db.Float, nullable=True)

    landmarks_detected = db.Column(
        db.Boolean,
        default=True
    )

    error_message = db.Column(db.String(500), nullable=True)

    timestamp = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc)
    )

    session_id = db.Column(db.String(50), nullable=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=True,
        index=True
    )

    def to_dict(self):

        return {
            "id": self.id,
            "label": self.label,
            "confidence": self.confidence,
            "landmarks_detected": self.landmarks_detected,
            "error_message": self.error_message,
            "timestamp": self.timestamp.isoformat(),
            "session_id": self.session_id
        }


class Activity(db.Model):

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=False,
        index=True
    )

    activity_type = db.Column(
        db.String(30),
        nullable=False,
        index=True
    )

    title = db.Column(
        db.String(150),
        nullable=False
    )

    content = db.Column(
        db.Text,
        nullable=False
    )

    created_at = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True
    )

    def to_dict(self):

        return {
            "id": self.id,
            "activity_type": self.activity_type,
            "title": self.title,
            "content": self.content,
            "created_at": self.created_at.isoformat()
        }


# =========================================
# LEARNING PROGRESS MODEL
# =========================================

class LearningProgress(db.Model):

    __tablename__ = "learning_progress"

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=False,
        index=True
    )

    lesson_slug = db.Column(
        db.String(100),
        nullable=False
    )

    lesson_title = db.Column(
        db.String(150),
        nullable=False
    )

    completed_at = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    __table_args__ = (
        db.UniqueConstraint(
            "user_id",
            "lesson_slug",
            name="unique_user_lesson"
        ),
    )


class GestureInfo(db.Model):

    id = db.Column(db.Integer, primary_key=True)

    name = db.Column(
        db.String(100),
        unique=True,
        nullable=False
    )

    description = db.Column(db.Text, nullable=True)

    category = db.Column(db.String(50), nullable=True)

    image_path = db.Column(db.String(200), nullable=True)

    created_at = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc)
    )


class Statistics(db.Model):

    id = db.Column(db.Integer, primary_key=True)

    total_predictions = db.Column(db.Integer, default=0)

    successful_predictions = db.Column(db.Integer, default=0)

    failed_predictions = db.Column(db.Integer, default=0)

    last_updated = db.Column(
        db.DateTime,
        default=lambda: datetime.now(timezone.utc)
    )


# =========================================
# DATABASE MIGRATION
# =========================================

def migrate_database():

    inspector = inspect(db.engine)

    tables = inspector.get_table_names()

    if "prediction" in tables:

        columns = [
            column["name"]
            for column in inspector.get_columns("prediction")
        ]

        if "user_id" not in columns:

            print("Adding user_id column to prediction table...")

            with db.engine.begin() as connection:

                connection.execute(
                    text(
                        "ALTER TABLE prediction "
                        "ADD COLUMN user_id INTEGER "
                        "REFERENCES user(id)"
                    )
                )

    with db.engine.begin() as connection:

        connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS "
                "ix_prediction_user_id "
                "ON prediction (user_id)"
            )
        )


# =========================================
# LOGIN REQUIRED DECORATOR
# =========================================

def login_required(route_function):

    @wraps(route_function)
    def wrapper(*args, **kwargs):

        user_id = session.get("user_id")

        if not user_id:

            if request.path.startswith("/api/") or request.path == "/predict":

                return jsonify({
                    "success": False,
                    "error": "Please log in to continue."
                }), 401

            return redirect(url_for("login"))

        if not db.session.get(User, user_id):

            session.clear()

            if request.path.startswith("/api/") or request.path == "/predict":

                return jsonify({
                    "success": False,
                    "error": "Your account is no longer available."
                }), 401

            flash("Please log in again.", "error")

            return redirect(url_for("login"))

        return route_function(*args, **kwargs)

    return wrapper


# =========================================
# AUTHENTICATION ROUTES
# =========================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if "user_id" in session:
        return redirect(url_for("index"))

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or not password or not confirm_password:

            flash("Please fill in all fields.", "error")
            return render_template("register.html")

        if len(name) > 100 or len(email) > 150:

            flash("Name or email is too long.", "error")
            return render_template("register.html")

        if len(password) < 8:

            flash("Password must contain at least 8 characters.", "error")
            return render_template("register.html")

        if password != confirm_password:

            flash("Passwords do not match.", "error")
            return render_template("register.html")

        existing_user = User.query.filter_by(email=email).first()

        if existing_user:

            flash("An account with this email already exists.", "error")
            return render_template("register.html")

        try:

            new_user = User(
                name=name,
                email=email,
                password=generate_password_hash(password)
            )

            db.session.add(new_user)
            db.session.commit()

            flash("Registration successful! Please log in.", "success")

            return redirect(url_for("login"))

        except Exception as e:

            db.session.rollback()

            print("Registration error:", e)

            flash("Something went wrong. Please try again.", "error")

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:
        return redirect(url_for("index"))

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:

            flash("Please enter your email and password.", "error")
            return render_template("login.html")

        user = User.query.filter_by(email=email).first()

        if user and check_password_hash(user.password, password):

            session.clear()

            session["user_id"] = user.id
            session["user_name"] = user.name

            flash("Welcome back, " + user.name + "!", "success")

            return redirect(url_for("index"))

        flash("Invalid email or password.", "error")

    return render_template("login.html")


@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out successfully.", "success")

    return redirect(url_for("login"))


# =========================================
# USER PROFILE
# =========================================

@app.route("/profile")
@login_required
def profile():

    user = db.session.get(User, session["user_id"])

    total_predictions = Prediction.query.filter_by(
        user_id=user.id,
        landmarks_detected=True
    ).count()

    distinct_gestures = db.session.query(
        func.count(func.distinct(Prediction.label))
    ).filter(
        Prediction.user_id == user.id,
        Prediction.landmarks_detected == True
    ).scalar() or 0

    return render_template(
        "profile.html",
        user=user,
        total_predictions=total_predictions,
        distinct_gestures=distinct_gestures
    )


# =========================================
# EDIT PROFILE
# =========================================

@app.route("/profile/edit", methods=["GET", "POST"])
@login_required
def edit_profile():

    user = db.session.get(User, session["user_id"])

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()

        if not name or not email:

            flash("Please fill in all fields.", "error")

            return render_template(
                "edit_profile.html",
                user=user
            )

        if len(name) > 100 or len(email) > 150:

            flash("Name or email is too long.", "error")

            return render_template(
                "edit_profile.html",
                user=user
            )

        existing_user = User.query.filter(
            func.lower(User.email) == email,
            User.id != user.id
        ).first()

        if existing_user:

            flash("This email is already registered.", "error")

            return render_template(
                "edit_profile.html",
                user=user
            )

        try:

            user.name = name
            user.email = email

            db.session.commit()

            session["user_name"] = user.name

            flash("Profile updated successfully.", "success")

            return redirect(url_for("profile"))

        except Exception as e:

            db.session.rollback()

            print("Profile update error:", e)

            flash("Unable to update profile.", "error")

    return render_template(
        "edit_profile.html",
        user=user
    )


# =========================================
# CHANGE PASSWORD
# =========================================

@app.route("/profile/change-password", methods=["GET", "POST"])
@login_required
def change_password():

    user = db.session.get(User, session["user_id"])

    if request.method == "POST":

        current_password = request.form.get("current_password", "")
        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not current_password or not new_password or not confirm_password:

            flash("Please fill in all fields.", "error")

            return render_template("change_password.html")

        if not check_password_hash(user.password, current_password):

            flash("Your current password is incorrect.", "error")

            return render_template("change_password.html")

        if len(new_password) < 8:

            flash(
                "New password must contain at least 8 characters.",
                "error"
            )

            return render_template("change_password.html")

        if new_password != confirm_password:

            flash("New passwords do not match.", "error")

            return render_template("change_password.html")

        if check_password_hash(user.password, new_password):

            flash(
                "Your new password must be different from the current password.",
                "error"
            )

            return render_template("change_password.html")

        try:

            user.password = generate_password_hash(new_password)

            db.session.commit()

            flash("Password changed successfully.", "success")

            return redirect(url_for("profile"))

        except Exception as e:

            db.session.rollback()

            print("Password change error:", e)

            flash("Unable to change password.", "error")

    return render_template("change_password.html")


# =========================================
# DELETE ACCOUNT
# =========================================

@app.route("/profile/delete", methods=["POST"])
@login_required
def delete_account():

    user = db.session.get(User, session["user_id"])

    password = request.form.get("password", "")

    if not password:

        flash("Please enter your password to delete your account.", "error")

        return redirect(url_for("profile"))

    if not check_password_hash(user.password, password):

        flash("Incorrect password. Your account was not deleted.", "error")

        return redirect(url_for("profile"))

    try:

        Prediction.query.filter_by(
            user_id=user.id
        ).delete(synchronize_session=False)

        Activity.query.filter_by(
            user_id=user.id
        ).delete(synchronize_session=False)

        LearningProgress.query.filter_by(
            user_id=user.id
        ).delete(synchronize_session=False)

        db.session.delete(user)

        db.session.commit()

        session.clear()

        flash(
            "Your account and associated history have been deleted.",
            "success"
        )

        return redirect(url_for("login"))

    except Exception as e:

        db.session.rollback()

        print("Account deletion error:", e)

        flash(
            "Unable to delete your account. Please try again.",
            "error"
        )

        return redirect(url_for("profile"))


# =========================================
# MODEL ARCHITECTURE
# =========================================

class LandmarkTransformer(nn.Module):

    def __init__(
        self,
        input_dim=126,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        num_classes=37
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, embed_dim),
            nn.ReLU(),
            nn.BatchNorm1d(embed_dim),
            nn.Dropout(0.3),

            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        return self.network(x)


# =========================================
# LOAD TRAINED MODEL
# =========================================

model = LandmarkTransformer(
    input_dim=INPUT_DIM,
    num_classes=NUM_CLASSES
).to(DEVICE)

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"Checkpoint not found: {MODEL_PATH}"
    )

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

print("Trained model loaded successfully!")
print("Device:", DEVICE)


# =========================================
# MEDIAPIPE SETUP
# =========================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


# =========================================
# EXTRACT TWO-HAND LANDMARKS
# =========================================

def extract_landmarks(results):

    hand_data = {
        "Left": None,
        "Right": None
    }

    if results.multi_hand_landmarks:

        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):

            hand_label = handedness.classification[0].label

            if hand_label in hand_data:
                hand_data[hand_label] = hand_landmarks

    landmarks = []

    for hand_label in ["Left", "Right"]:

        if hand_data[hand_label] is not None:

            for lm in hand_data[hand_label].landmark:

                landmarks.extend([
                    lm.x,
                    lm.y,
                    lm.z
                ])

        else:

            landmarks.extend([0.0] * 63)

    return landmarks


# =========================================
# STATISTICS HELPER
# =========================================

def update_statistics(success=True):

    stats = Statistics.query.first()

    if not stats:

        stats = Statistics(
            total_predictions=0,
            successful_predictions=0,
            failed_predictions=0
        )

        db.session.add(stats)

    stats.total_predictions += 1

    if success:
        stats.successful_predictions += 1
    else:
        stats.failed_predictions += 1

    stats.last_updated = datetime.now(timezone.utc)

    db.session.commit()


# =========================================
# INITIALIZE GESTURES
# =========================================

def initialize_gestures():

    categories = {

        "Hello": "Basic Greetings",
        "Goodbye": "Basic Greetings",
        "ThankYou": "Basic Greetings",
        "Please": "Basic Greetings",

        "Yes": "Common Responses",
        "No": "Common Responses",
        "Maybe": "Common Responses",
        "OK": "Common Responses",

        "Help": "Basic Needs",
        "Water": "Basic Needs",
        "Food": "Basic Needs",
        "Bathroom": "Basic Needs",

        "Happy": "Emotions",
        "Sad": "Emotions",
        "Love": "Emotions",
        "Sorry": "Emotions",

        "Today": "Time Related",
        "Tomorrow": "Time Related",
        "Later": "Time Related",
        "Now": "Time Related",

        "What": "Questions",
        "Where": "Questions",
        "When": "Questions",
        "How": "Questions",

        "One": "Numbers",
        "Two": "Numbers",
        "Three": "Numbers",
        "Four": "Numbers",
        "Five": "Numbers",

        "Want": "Common Actions",
        "Need": "Common Actions",
        "Give": "Common Actions",
        "Take": "Common Actions",

        "Mother": "Family",
        "Father": "Family",
        "Family": "Family",
        "Friend": "Family"
    }

    for name, category in categories.items():

        if not GestureInfo.query.filter_by(name=name).first():

            gesture = GestureInfo(
                name=name,
                category=category,
                description=f"Sign for {name.lower()} in sign language."
            )

            db.session.add(gesture)

    db.session.commit()


# =========================================
# HOME PAGE
# =========================================

@app.route("/")
@login_required
def index():

    user_id = session["user_id"]

    total_predictions = Prediction.query.filter_by(
        user_id=user_id,
        landmarks_detected=True
    ).count()

    distinct_gestures = db.session.query(
        func.count(func.distinct(Prediction.label))
    ).filter(
        Prediction.user_id == user_id,
        Prediction.landmarks_detected == True
    ).scalar() or 0

    most_common = db.session.query(
        Prediction.label,
        func.count(Prediction.id).label("total")
    ).filter(
        Prediction.user_id == user_id,
        Prediction.landmarks_detected == True
    ).group_by(
        Prediction.label
    ).order_by(
        desc(func.count(Prediction.id))
    ).first()

    most_common_gesture = (
        most_common[0] if most_common else "None yet"
    )

    week_ago = (
        datetime.now(timezone.utc)
        - timedelta(days=7)
    )

    recent_predictions = Prediction.query.filter(
        Prediction.user_id == user_id,
        Prediction.landmarks_detected == True,
        Prediction.timestamp >= week_ago
    ).count()

    return render_template(
        "index.html",
        total_predictions=total_predictions,
        distinct_gestures=distinct_gestures,
        most_common_gesture=most_common_gesture,
        recent_predictions=recent_predictions
    )


# =========================================
# DETECTION PAGE
# =========================================

@app.route("/detect")
@login_required
def detect():

    return render_template("detect.html")


# =========================================
# GESTURES PAGE
# =========================================

@app.route("/gestures")
@login_required
def gestures():

    category = request.args.get("category")

    if category:

        gesture_list = GestureInfo.query.filter_by(
            category=category
        ).order_by(GestureInfo.name).all()

    else:

        gesture_list = GestureInfo.query.order_by(
            GestureInfo.name
        ).all()

    categories = db.session.query(
        GestureInfo.category
    ).distinct().all()

    categories = [cat[0] for cat in categories]

    return render_template(
        "gestures.html",
        gestures=gesture_list,
        categories=categories,
        selected_category=category
    )


# =========================================
# UNIFIED PERSONAL HISTORY PAGE
# =========================================

@app.route("/history")
@login_required
def history():

    user_id = session["user_id"]

    selected_type = request.args.get(
        "type", "all"
    ).lower()

    allowed_types = [
        "all",
        "gesture",
        "quiz",
        "learning"
    ]

    if selected_type not in allowed_types:
        selected_type = "all"

    page = max(
        1,
        request.args.get("page", 1, type=int)
    )

    per_page = 10

    history_items = []

    if selected_type in ["all", "gesture"]:

        predictions = Prediction.query.filter_by(
            user_id=user_id
        ).all()

        for prediction in predictions:

            history_items.append({

                "id": f"gesture-{prediction.id}",

                "activity_type": "gesture",

                "type_label": "Gesture Recognition",

                "title": prediction.label,

                "content": (
                    prediction.error_message
                    if prediction.error_message
                    else prediction.label
                ),

                "timestamp": prediction.timestamp,

                "confidence": prediction.confidence,

                "landmarks_detected": prediction.landmarks_detected,

                "replay": False

            })

    activity_types = (
        ["quiz", "learning"]
        if selected_type == "all"
        else [selected_type]
    )

    if selected_type != "gesture":

        activities = Activity.query.filter(
            Activity.user_id == user_id,
            Activity.activity_type.in_(activity_types)
        ).all()

        for activity in activities:

            history_items.append({

                "id": f"{activity.activity_type}-{activity.id}",

                "activity_type": activity.activity_type,

                "type_label": activity.activity_type.title(),

                "title": activity.title,

                "content": activity.content,

                "timestamp": activity.created_at,

                "confidence": None,

                "landmarks_detected": None,

                "replay": False

            })

    history_items.sort(
        key=lambda item: (
            item["timestamp"].replace(tzinfo=None)
            if item["timestamp"] and item["timestamp"].tzinfo
            else item["timestamp"] or datetime.min
        ),
        reverse=True
    )

    total_items = len(history_items)

    total_pages = max(
        1,
        ceil(total_items / per_page)
    )

    if page > total_pages:
        page = total_pages

    start = (page - 1) * per_page
    end = start + per_page

    paginated_items = history_items[start:end]

    return render_template(
        "history.html",
        history_items=paginated_items,
        selected_type=selected_type,
        page=page,
        total_pages=total_pages,
        total_items=total_items,
        has_prev=page > 1,
        has_next=page < total_pages,
        prev_num=page - 1,
        next_num=page + 1
    )


# =========================================
# PERSONAL STATISTICS PAGE
# =========================================

@app.route("/statistics")
@login_required
def statistics():

    user_id = session["user_id"]

    total_predictions = Prediction.query.filter_by(
        user_id=user_id
    ).count()

    successful_predictions = Prediction.query.filter_by(
        user_id=user_id,
        landmarks_detected=True
    ).count()

    failed_predictions = Prediction.query.filter_by(
        user_id=user_id,
        landmarks_detected=False
    ).count()

    stats = Statistics(
        total_predictions=total_predictions,
        successful_predictions=successful_predictions,
        failed_predictions=failed_predictions
    )

    raw_stats = db.session.query(
        Prediction.label,
        func.count(Prediction.id).label("count")
    ).filter(
        Prediction.user_id == user_id,
        Prediction.landmarks_detected == True
    ).group_by(
        Prediction.label
    ).order_by(
        desc(func.count(Prediction.id))
    ).limit(10).all()

    gesture_stats = [
        (item.label, item.count)
        for item in raw_stats
    ]

    week_ago = (
        datetime.now(timezone.utc)
        - timedelta(days=7)
    )

    recent_predictions = Prediction.query.filter(
        Prediction.user_id == user_id,
        Prediction.timestamp >= week_ago
    ).count()

    return render_template(
        "statistics.html",
        stats=stats,
        gesture_stats=gesture_stats,
        recent_predictions=recent_predictions
    )


# =========================================
# SIGN LANGUAGE LEARNING PAGE
# =========================================

@app.route("/learn")
@login_required
def learn():

    return render_template("learn.html")


# =========================================
# LEARNING PROGRESS API
# =========================================

LEARNING_LESSONS = {
    "basics": "Introduction to Indian Sign Language",
    "greetings": "Greetings and Introductions",
    "family": "Family and Relationships",
    "everyday": "Everyday Vocabulary",
    "numbers": "Numbers and Communication"
}


@app.route("/api/learn/progress", methods=["GET"])
@login_required
def get_learning_progress():

    user_id = session["user_id"]

    records = LearningProgress.query.filter_by(
        user_id=user_id
    ).order_by(
        desc(LearningProgress.completed_at)
    ).all()

    return jsonify({

        "success": True,

        "completed_lessons": [
            {
                "slug": record.lesson_slug,
                "title": record.lesson_title,
                "completed_at": record.completed_at.isoformat()
            }
            for record in records
        ],

        "total_completed": len(records),

        "total_lessons": len(LEARNING_LESSONS)

    })


@app.route("/api/learn/complete", methods=["POST"])
@login_required
def complete_learning_lesson():

    data = request.get_json(silent=True) or {}

    lesson_slug = str(
        data.get("lesson_slug", "")
    ).strip()

    if lesson_slug not in LEARNING_LESSONS:

        return jsonify({
            "success": False,
            "error": "Invalid lesson."
        }), 400

    lesson_title = LEARNING_LESSONS[lesson_slug]

    user_id = session["user_id"]

    existing = LearningProgress.query.filter_by(
        user_id=user_id,
        lesson_slug=lesson_slug
    ).first()

    if existing:

        return jsonify({
            "success": True,
            "already_completed": True,
            "message": "This lesson is already completed."
        })

    try:

        progress = LearningProgress(
            user_id=user_id,
            lesson_slug=lesson_slug,
            lesson_title=lesson_title
        )

        activity = Activity(
            user_id=user_id,
            activity_type="learning",
            title=lesson_title,
            content="Completed learning lesson."
        )

        db.session.add(progress)
        db.session.add(activity)

        db.session.commit()

        return jsonify({

            "success": True,

            "already_completed": False,

            "message": "Lesson completed successfully."

        }), 201

    except Exception:

        db.session.rollback()

        app.logger.exception(
            "Learning progress save error"
        )

        return jsonify({
            "success": False,
            "error": "Unable to save lesson progress."
        }), 500


# =========================================
# INTERACTIVE LEARNING QUIZ
# =========================================

@app.route("/quiz")
@login_required
def quiz():

    return render_template("quiz.html")


# =========================================
# ABOUT PAGE
# =========================================

@app.route("/about")
@login_required
def about():

    return render_template("about.html")


# =========================================
# SAVE ACTIVITY API
# =========================================

@app.route("/api/activity", methods=["POST"])
@login_required
def save_activity():

    data = request.get_json(silent=True) or {}

    activity_type = str(
        data.get("activity_type", "")
    ).strip().lower()

    title = str(
        data.get("title", "")
    ).strip()

    content = str(
        data.get("content", "")
    ).strip()

    allowed_types = [
        "quiz",
        "learning"
    ]

    if activity_type not in allowed_types:

        return jsonify({
            "success": False,
            "error": "Invalid activity type."
        }), 400

    if not content:

        return jsonify({
            "success": False,
            "error": "Activity content cannot be empty."
        }), 400

    if len(content) > 5000:

        return jsonify({
            "success": False,
            "error": "Activity content is too long."
        }), 400

    if not title:

        default_titles = {
            "quiz": "Quiz Attempt",
            "learning": "Learning Activity"
        }

        title = default_titles[activity_type]

    if len(title) > 150:

        return jsonify({
            "success": False,
            "error": "Activity title is too long."
        }), 400

    try:

        activity = Activity(
            user_id=session["user_id"],
            activity_type=activity_type,
            title=title,
            content=content
        )

        db.session.add(activity)
        db.session.commit()

        return jsonify({
            "success": True,
            "message": "Activity saved successfully.",
            "activity": activity.to_dict()
        }), 201

    except Exception as e:

        db.session.rollback()

        print("Activity save error:", e)

        return jsonify({
            "success": False,
            "error": "Unable to save activity."
        }), 500


# =========================================
# PREDICTION API
# =========================================

@app.route("/predict", methods=["POST"])
@login_required
def predict():

    data = request.get_json(silent=True)

    if not data or "image" not in data:

        return jsonify({
            "error": "No image provided"
        }), 400

    session_id = data.get("session_id", "unknown")

    user_id = session["user_id"]

    try:

        image_data = data["image"].split(",")[-1]

        image_bytes = base64.b64decode(image_data)

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        image_np = np.array(image)

        results = hands.process(image_np)

        if not results.multi_hand_landmarks:

            prediction = Prediction(
                label="No Hand Detected",
                confidence=0.0,
                landmarks_detected=False,
                session_id=session_id,
                user_id=user_id
            )

            db.session.add(prediction)
            db.session.commit()

            update_statistics(success=False)

            return jsonify({
                "error": "No hand detected",
                "label": "No Hand Detected",
                "confidence": 0.0
            })

        landmarks = extract_landmarks(results)

        if len(landmarks) != INPUT_DIM:
            raise ValueError("Incorrect landmark dimension")

        input_tensor = torch.tensor(
            landmarks,
            dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)

        with torch.no_grad():

            outputs = model(input_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, predicted = torch.max(
                probabilities,
                dim=1
            )

        label = CLASS_NAMES[predicted.item()]

        confidence_value = float(confidence.item())

        prediction = Prediction(
            label=label,
            confidence=confidence_value,
            landmarks_detected=True,
            session_id=session_id,
            user_id=user_id
        )

        db.session.add(prediction)
        db.session.commit()

        update_statistics(success=True)

        return jsonify({
            "label": label,
            "confidence": confidence_value,
            "landmarks_detected": True,
            "hands_detected": len(results.multi_hand_landmarks)
        })

    except Exception as e:

        db.session.rollback()

        print("Prediction error:", e)

        return jsonify({
            "error": str(e)
        }), 500


# =========================================
# PERSONAL PREDICTION HISTORY API
# =========================================

@app.route("/api/predictions", methods=["GET"])
@login_required
def get_predictions():

    limit = request.args.get(
        "limit", 50, type=int
    )

    limit = max(1, min(limit, 200))

    predictions = Prediction.query.filter_by(
        user_id=session["user_id"]
    ).order_by(
        desc(Prediction.timestamp)
    ).limit(limit).all()

    return jsonify([
        prediction.to_dict()
        for prediction in predictions
    ])


# =========================================
# CLEAR ALL PERSONAL HISTORY API
# =========================================

@app.route("/api/clear_history", methods=["POST"])
@login_required
def clear_history():

    user_id = session["user_id"]

    try:

        Prediction.query.filter_by(
            user_id=user_id
        ).delete(synchronize_session=False)

        Activity.query.filter_by(
            user_id=user_id
        ).delete(synchronize_session=False)

        LearningProgress.query.filter_by(
            user_id=user_id
        ).delete(synchronize_session=False)

        db.session.commit()

        return jsonify({
            "success": True,
            "message": "Your complete history has been cleared."
        })

    except Exception as e:

        db.session.rollback()

        print("Clear history error:", e)

        return jsonify({
            "success": False,
            "error": "Unable to clear history."
        }), 500


# =========================================
# DATABASE INITIALIZATION
# =========================================

with app.app_context():

    db.create_all()

    migrate_database()

    initialize_gestures()

    print("Database initialized successfully!")


# =========================================
# RUN APPLICATION
# =========================================

if __name__ == "__main__":

    app.run(debug=True)
