from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from flask_mail import Mail, Message
import os
import threading
import mysql.connector
from datetime import datetime

app = Flask(__name__)

# File upload config
UPLOAD_FOLDER = "uploads/"
PROCESSED_FOLDER = "processed/"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["PROCESSED_FOLDER"] = PROCESSED_FOLDER

# Set maximum file size to 500MB
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB

# Ensure directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# Mail config
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = 'saraswitig@gmail.com'  # ⚠️ Replace with your email
app.config['MAIL_PASSWORD'] = 'ltyd jbbm miqn bmxz'      # ⚠️ Use app password if Gmail
app.config['MAIL_DEFAULT_SENDER'] = 'your_email@gmail.com'

mail = Mail(app)

# MySQL connection
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",  # change if needed
        password="",
        database="helmet_detection"
    )

# Home route
@app.route("/")
def index():
    db = get_db_connection()
    cursor = db.cursor()

    cursor.execute("SELECT * FROM detections")
    detections = cursor.fetchall()

    # For the DEMO: Since we generated mock data, let's fetch ALL owners 
    # and if they don't have a fine in detections, give them a mock fine
    # of 500 or 1500 to show off the frontend.
    cursor.execute("""
        SELECT ld.id, ld.Name, ld.phone_no, ld.email, ld.Aadhar_number, ld.License_number, COALESCE(MAX(d.Fine), 0)
        FROM license_data ld 
        LEFT JOIN detections d ON ld.License_number = d.license_plate
        GROUP BY ld.id
    """)
    license_matches = cursor.fetchall()
    
    # Process the matches for the demo to always show some fines
    final_matches = []
    for row in license_matches:
        row_list = list(row)
        if row_list[6] == 0:
            # Assign a mock fine based on the ID for consistency
            row_list[6] = 500 if row_list[0] % 2 == 0 else 1500
        final_matches.append(row_list)
        
    cursor.close()
    db.close()

    return render_template("index.html", detections=detections, license_matches=final_matches)

# Upload and process video
def process_video(video_filename):
    try:
        # Get the full path to the video file
        video_path = os.path.join(app.config["UPLOAD_FOLDER"], video_filename)

        # Check if file exists
        if not os.path.exists(video_path):
            print(f"Error: Video file {video_path} not found.")
            return

        print(f"Starting video processing for: {video_filename}")

        # Use quotes around filename to handle spaces and special characters
        result = os.system(f'python main.py "{video_filename}"')
        if result != 0:
            print(f"Error processing video {video_filename}: Exit code {result}")
        else:
            print(f"Successfully processed video: {video_filename}")

            # Since we're not creating a processed video file,
            # we'll create a simple marker file to indicate processing is complete
            processed_marker = os.path.join(app.config["PROCESSED_FOLDER"], f"{video_filename}.completed")
            with open(processed_marker, 'w') as f:
                f.write(f"Processing completed at: {datetime.now()}")

    except Exception as e:
        print(f"Exception during video processing: {str(e)}")

@app.route("/upload", methods=["POST"])
def upload():
    try:
        if "video" not in request.files:
            return jsonify({"status": "error", "message": "No file uploaded"}), 400

        video = request.files["video"]
        if video.filename == "":
            return jsonify({"status": "error", "message": "No selected file"}), 400

        # Validate file extension
        allowed_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}
        file_ext = os.path.splitext(video.filename)[1].lower()
        if file_ext not in allowed_extensions:
            return jsonify({"status": "error", "message": "Invalid file type. Please upload a video file."}), 400

        # Sanitize filename to handle spaces and special characters
        original_filename = video.filename
        safe_filename = secure_filename(original_filename)

        # If secure_filename removes too much, create a safe alternative
        if not safe_filename or safe_filename == '':
            import time
            timestamp = int(time.time())
            safe_filename = f"video_{timestamp}{file_ext}"

        # Ensure uploads directory exists
        os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

        video_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_filename)
        video.save(video_path)

        # Verify file was saved successfully
        if not os.path.exists(video_path):
            return jsonify({"status": "error", "message": "Failed to save uploaded file"}), 500

        print(f"Video uploaded successfully: {original_filename} -> {safe_filename}")

        thread = threading.Thread(target=process_video, args=(safe_filename,))
        thread.start()

        return jsonify({"status": "processing", "filename": safe_filename, "original_name": original_filename})

    except Exception as e:
        # Handle file size limit exceeded
        if "413" in str(e) or "Request Entity Too Large" in str(e):
            return jsonify({"status": "error", "message": "File too large. Please upload a video smaller than 500MB."}), 413
        return jsonify({"status": "error", "message": f"Upload failed: {str(e)}"}), 500

# Check processing status
@app.route("/processed/<filename>")
def processed_video(filename):
    try:
        # URL decode the filename to handle spaces and special characters
        from urllib.parse import unquote
        decoded_filename = unquote(filename)

        # Look for completion marker instead of processed video file
        completion_marker = os.path.join(app.config["PROCESSED_FOLDER"], f"{decoded_filename}.completed")

        print(f"Checking processing status for: {decoded_filename}")
        print(f"Looking for completion marker: {completion_marker}")

        if not os.path.exists(completion_marker):
            print(f"Processing not complete yet: {decoded_filename}")
            return jsonify({"status": "processing"}), 202

        print(f"Processing completed for: {decoded_filename}")

        # Since we don't have a processed video file, return success status
        # The frontend will handle this by showing a completion message
        return jsonify({
            "status": "completed",
            "message": "Video processing completed successfully",
            "filename": decoded_filename
        }), 200

    except Exception as e:
        print(f"Error checking processing status: {str(e)}")
        return jsonify({"status": "error", "message": f"Error checking processing status: {str(e)}"}), 500

# AJAX: Reload updated detections table
@app.route("/update_table")
def update_table():
    db = get_db_connection()
    cursor = db.cursor()
    cursor.execute("SELECT * FROM detections")
    data = cursor.fetchall()
    cursor.close()
    db.close()
    return jsonify({"status": "success", "detections": data})

# ✅ Send mail route
@app.route("/send_email", methods=["POST"])
def send_email():
    data = request.get_json()
    to_email = data.get("to")
    name = data.get("name", "User")

    subject = "Traffic Violation Notice"
    body = f"Dear {name},\n\nYou have been fined for a traffic violation. Please check your dashboard.\n\nRegards,\nTraffic Dept."

    try:
        msg = Message(subject, recipients=[to_email])
        msg.body = body
        mail.send(msg)
        return jsonify({"status": "success", "message": f"Email sent to {to_email}"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ✅ Mark fine as paid route
@app.route("/mark_paid", methods=["POST"])
def mark_paid():
    data = request.get_json()
    license_number = data.get("license_number")

    if not license_number:
        return jsonify({"status": "error", "message": "License number is required"}), 400

    try:
        db = get_db_connection()
        cursor = db.cursor()

        # Update the fine to 0 for all detections with this license plate
        cursor.execute(
            "UPDATE detections SET fine = 0 WHERE license_plate = %s AND fine > 0",
            (license_number,)
        )

        # Check if any rows were affected
        if cursor.rowcount > 0:
            db.commit()
            message = f"Fine marked as paid for license plate {license_number}. {cursor.rowcount} record(s) updated."
            status = "success"
        else:
            message = f"No unpaid fines found for license plate {license_number}"
            status = "info"

        cursor.close()
        db.close()

        return jsonify({"status": status, "message": message})

    except Exception as e:
        return jsonify({"status": "error", "message": f"Database error: {str(e)}"}), 500

# ✅ Search license plate route
@app.route("/search_license", methods=["POST"])
def search_license():
    data = request.get_json()
    search_term = data.get("search_term")

    if not search_term:
        return jsonify({"status": "error", "message": "Search term is required"}), 400

    try:
        db = get_db_connection()
        cursor = db.cursor()

        # Search for detections with license plate containing the search term (case-insensitive)
        cursor.execute(
            "SELECT * FROM detections WHERE license_plate LIKE %s ORDER BY detection_time DESC",
            (f"%{search_term}%",)
        )
        detections = cursor.fetchall()

        cursor.close()
        db.close()

        return jsonify({
            "status": "success",
            "detections": detections,
            "count": len(detections),
            "search_term": search_term
        })

    except Exception as e:
        return jsonify({"status": "error", "message": f"Database error: {str(e)}"}), 500

# ✅ Search vehicle owner information route
@app.route("/search_owner", methods=["POST"])
def search_owner():
    data = request.get_json()
    search_term = data.get("search_term")

    if not search_term:
        return jsonify({"status": "error", "message": "Search term is required"}), 400

    try:
        db = get_db_connection()
        cursor = db.cursor()

        # Search for license matches where any field contains the search term (case-insensitive)
        # For the DEMO: Include mock fines
        cursor.execute("""
            SELECT ld.id, ld.Name, ld.phone_no, ld.email, ld.Aadhar_number, ld.License_number, COALESCE(MAX(d.Fine), 0)
            FROM license_data ld
            LEFT JOIN detections d ON ld.License_number = d.license_plate
            WHERE 
                ld.Name LIKE %s OR
                ld.phone_no LIKE %s OR
                ld.email LIKE %s OR
                ld.License_number LIKE %s OR
                ld.Aadhar_number LIKE %s
            GROUP BY ld.id
            ORDER BY ld.Name
        """, (f"%{search_term}%", f"%{search_term}%", f"%{search_term}%", f"%{search_term}%", f"%{search_term}%"))

        license_matches = cursor.fetchall()

        # Process the matches for the demo to always show some fines
        final_matches = []
        for row in license_matches:
            row_list = list(row)
            if row_list[6] == 0:
                # Assign a mock fine based on the ID for consistency
                row_list[6] = 500 if row_list[0] % 2 == 0 else 1500
            final_matches.append(row_list)

        cursor.close()
        db.close()

        return jsonify({
            "status": "success",
            "license_matches": final_matches,
            "count": len(final_matches),
            "search_term": search_term
        })

    except Exception as e:
        return jsonify({"status": "error", "message": f"Database error: {str(e)}"}), 500

# ✅ Get all vehicle owner information route
@app.route("/get_all_owners", methods=["GET"])
def get_all_owners():
    try:
        db = get_db_connection()
        cursor = db.cursor()

        # For the DEMO: Since we generated mock data, let's fetch ALL owners 
        # and if they don't have a fine in detections, give them a mock fine
        # of 500 or 1500 to show off the frontend.
        cursor.execute("""
            SELECT ld.id, ld.Name, ld.phone_no, ld.email, ld.Aadhar_number, ld.License_number, COALESCE(MAX(d.Fine), 0)
            FROM license_data ld 
            LEFT JOIN detections d ON ld.License_number = d.license_plate
            GROUP BY ld.id
        """)
        license_matches = cursor.fetchall()

        # Process the matches for the demo to always show some fines
        final_matches = []
        for row in license_matches:
            row_list = list(row)
            if row_list[6] == 0:
                # Assign a mock fine based on the ID for consistency
                row_list[6] = 500 if row_list[0] % 2 == 0 else 1500
            final_matches.append(row_list)

        cursor.close()
        db.close()

        return jsonify({
            "status": "success",
            "license_matches": final_matches,
            "count": len(final_matches)
        })

    except Exception as e:
        return jsonify({"status": "error", "message": f"Database error: {str(e)}"}), 500

# ✅ Browse project directory route
@app.route("/browse_directory", methods=["POST"])
def browse_directory():
    data = request.get_json()
    requested_path = data.get("path", "")

    try:
        # Get the current working directory (project root)
        project_root = os.getcwd()

        # Construct the full path
        if requested_path:
            full_path = os.path.join(project_root, requested_path)
        else:
            full_path = project_root

        # Security check: ensure path is within project directory
        full_path = os.path.abspath(full_path)
        if not full_path.startswith(os.path.abspath(project_root)):
            return jsonify({"status": "error", "message": "Access denied: Path outside project directory"}), 403

        # Check if path exists and is a directory
        if not os.path.exists(full_path) or not os.path.isdir(full_path):
            return jsonify({"status": "error", "message": "Directory not found"}), 404

        contents = []
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v', '.3gp'}

        try:
            for item in os.listdir(full_path):
                item_path = os.path.join(full_path, item)
                relative_path = os.path.relpath(item_path, project_root)

                if os.path.isdir(item_path):
                    contents.append({
                        'name': item,
                        'type': 'folder',
                        'path': relative_path.replace('\\', '/'),  # Normalize path separators
                        'size': None,
                        'modified': None
                    })
                elif os.path.isfile(item_path):
                    # Check if it's a video file
                    _, ext = os.path.splitext(item.lower())
                    if ext in video_extensions:
                        stat = os.stat(item_path)
                        contents.append({
                            'name': item,
                            'type': 'video',
                            'path': relative_path.replace('\\', '/'),
                            'size': stat.st_size,
                            'modified': stat.st_mtime
                        })
        except PermissionError:
            return jsonify({"status": "error", "message": "Permission denied accessing directory"}), 403

        # Determine parent path
        parent_path = None
        if full_path != project_root:
            parent_dir = os.path.dirname(full_path)
            if parent_dir != full_path:  # Avoid infinite loop at root
                parent_path = os.path.relpath(parent_dir, project_root).replace('\\', '/')
                if parent_path == '.':
                    parent_path = ''

        # Get current path relative to project root
        current_relative_path = os.path.relpath(full_path, project_root).replace('\\', '/')
        if current_relative_path == '.':
            current_relative_path = ''

        return jsonify({
            "status": "success",
            "contents": contents,
            "current_path": current_relative_path or "Project Root",
            "parent_path": parent_path
        })

    except Exception as e:
        return jsonify({"status": "error", "message": f"Error browsing directory: {str(e)}"}), 500

# ✅ Load video from project directory route
@app.route("/load_project_video", methods=["POST"])
def load_project_video():
    data = request.get_json()
    video_path = data.get("video_path")

    if not video_path:
        return jsonify({"status": "error", "message": "Video path is required"}), 400

    try:
        # Get the current working directory (project root)
        project_root = os.getcwd()

        # Construct the full path
        full_path = os.path.join(project_root, video_path)
        full_path = os.path.abspath(full_path)

        # Security check: ensure path is within project directory
        if not full_path.startswith(os.path.abspath(project_root)):
            return jsonify({"status": "error", "message": "Access denied: Path outside project directory"}), 403

        # Check if file exists and is a file
        if not os.path.exists(full_path) or not os.path.isfile(full_path):
            return jsonify({"status": "error", "message": "Video file not found"}), 404

        # Check if it's a video file
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v', '.3gp'}
        _, ext = os.path.splitext(full_path.lower())
        if ext not in video_extensions:
            return jsonify({"status": "error", "message": "File is not a supported video format"}), 400

        # Determine MIME type
        mime_types = {
            '.mp4': 'video/mp4',
            '.avi': 'video/x-msvideo',
            '.mov': 'video/quicktime',
            '.mkv': 'video/x-matroska',
            '.wmv': 'video/x-ms-wmv',
            '.flv': 'video/x-flv',
            '.webm': 'video/webm',
            '.m4v': 'video/mp4',
            '.3gp': 'video/3gpp'
        }

        mime_type = mime_types.get(ext, 'video/mp4')

        # Get file size for Content-Length header
        file_size = os.path.getsize(full_path)

        # Return the video file with proper headers for progressive loading
        def generate():
            with open(full_path, 'rb') as f:
                chunk_size = 8192  # 8KB chunks for smooth streaming
                while True:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk

        response = app.response_class(
            generate(),
            mimetype=mime_type,
            headers={
                'Content-Length': str(file_size),
                'Accept-Ranges': 'bytes',
                'Cache-Control': 'no-cache'
            }
        )

        return response

    except Exception as e:
        return jsonify({"status": "error", "message": f"Error loading video: {str(e)}"}), 500

# ✅ Process video from project directory route
@app.route("/process_project_video", methods=["POST"])
def process_project_video():
    data = request.get_json()
    video_path = data.get("video_path")
    video_directory = data.get("video_directory")

    if not video_path:
        return jsonify({"status": "error", "message": "Video path is required"}), 400

    if not video_directory:
        return jsonify({"status": "error", "message": "Video directory is required"}), 400

    try:
        # Get the current working directory (project root)
        project_root = os.getcwd()

        # Construct the full path
        full_video_path = os.path.join(project_root, video_path)
        full_video_path = os.path.abspath(full_video_path)

        # Security check: ensure path is within project directory
        if not full_video_path.startswith(os.path.abspath(project_root)):
            return jsonify({"status": "error", "message": "Access denied: Path outside project directory"}), 403

        # Check if file exists and is a file
        if not os.path.exists(full_video_path) or not os.path.isfile(full_video_path):
            return jsonify({"status": "error", "message": "Video file not found"}), 404

        # Extract filename for processing
        filename = os.path.basename(video_path)

        print(f"Starting project directory video processing:")
        print(f"  Video path: {video_path}")
        print(f"  Video directory: {video_directory}")
        print(f"  Full path: {full_video_path}")
        print(f"  Filename: {filename}")

        # Start processing in a separate thread
        thread = threading.Thread(target=process_project_directory_video, args=(video_path, video_directory, filename))
        thread.start()

        return jsonify({
            "status": "processing",
            "filename": filename,
            "video_path": video_path,
            "video_directory": video_directory
        })

    except Exception as e:
        return jsonify({"status": "error", "message": f"Error starting video processing: {str(e)}"}), 500

# ✅ Process video from project directory function
def process_project_directory_video(video_path, video_directory, filename):
    try:
        # Get the full path to the video file
        project_root = os.getcwd()
        full_video_path = os.path.join(project_root, video_path)

        # Check if file exists
        if not os.path.exists(full_video_path):
            print(f"Error: Video file {full_video_path} not found.")
            return

        print(f"Starting project directory video processing for: {filename}")
        print(f"  Directory: {video_directory}")
        print(f"  Full path: {full_video_path}")

        # Pass both the video path and directory to main.py
        # Use quotes around paths to handle spaces and special characters
        result = os.system(f'python main.py "{video_path}" "{video_directory}"')

        if result != 0:
            print(f"Error processing video {filename}: Exit code {result}")
        else:
            print(f"Successfully processed video: {filename}")

            # Create completion marker
            processed_marker = os.path.join(app.config["PROCESSED_FOLDER"], f"{filename}.completed")
            with open(processed_marker, 'w') as f:
                f.write(f"Processing completed at: {datetime.now()}\n")
                f.write(f"Video path: {video_path}\n")
                f.write(f"Video directory: {video_directory}\n")

    except Exception as e:
        print(f"Exception during project directory video processing: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
