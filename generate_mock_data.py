import mysql.connector
import random

def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="helmet_detection"
    )

def generate_mock_data():
    db = get_db_connection()
    cursor = db.cursor()

    # Clear existing mock data to avoid duplicates for testing
    cursor.execute("TRUNCATE TABLE license_data")
    
    # Also clear the fines to start fresh testing
    cursor.execute("TRUNCATE TABLE detections")

    # Common Indian First and Last Names for realistic mock data
    first_names = ["Rajesh", "Priya", "Amit", "Sneha", "Vikram", "Neha", "Rahul", "Pooja", "Sanjay", "Kavita"]
    last_names = ["Kumar", "Sharma", "Singh", "Patel", "Gupta", "Verma", "Reddy", "Yadav", "Iyer", "Nair"]

    # Sample license plates that might be detected in the test videos
    # We will also generate some random ones
    target_plates = ["KA01AB1234", "MH12CD5678", "DL01DE9012"] 

    mock_owners = []

    # Generate random owners for target plates
    for plate in target_plates:
        name = f"{random.choice(first_names)} {random.choice(last_names)}"
        aadhar = "".join([str(random.randint(0, 9)) for _ in range(12)])
        phone = f"9{''.join([str(random.randint(0, 9)) for _ in range(9)])}"
        email = f"{name.split()[0].lower()}.{name.split()[1].lower()}@example.com"
        mock_owners.append((name, phone, email, aadhar, plate))

    # Generate 20 more random owners
    for i in range(20):
        name = f"{random.choice(first_names)} {random.choice(last_names)}"
        aadhar = "".join([str(random.randint(0, 9)) for _ in range(12)])
        phone = f"9{''.join([str(random.randint(0, 9)) for _ in range(9)])}"
        email = f"{name.split()[0].lower()}.{name.split()[1].lower()}{random.randint(10,99)}@example.com"
        
        # Format like a real Indian license plate
        state_codes = ["KA", "MH", "DL", "TN", "UP", "GJ", "RJ"]
        state = random.choice(state_codes)
        rto = f"{random.randint(1, 99):02d}"
        letters = "".join([chr(random.randint(65, 90)) for _ in range(2)])
        numbers = f"{random.randint(1, 9999):04d}"
        plate = f"{state}{rto}{letters}{numbers}"
        
        mock_owners.append((name, phone, email, aadhar, plate))

    # Optional: check if columns exist and add them if they don't
    # Based on index.html and app.py, the table needs: id, Name, phone_no, email, Aadhar_number, License_number
    try:
        cursor.execute("ALTER TABLE license_data ADD COLUMN IF NOT EXISTS phone_no VARCHAR(15)")
        cursor.execute("ALTER TABLE license_data ADD COLUMN IF NOT EXISTS email VARCHAR(100)")
    except mysql.connector.Error as err:
        print(f"Column modification error (ignoring): {err}")

    # Insert data
    insert_query = """
    INSERT INTO license_data (Name, phone_no, email, Aadhar_number, License_number) 
    VALUES (%s, %s, %s, %s, %s)
    """
    
    cursor.executemany(insert_query, mock_owners)
    db.commit()

    print(f"Successfully inserted {cursor.rowcount} mock vehicle owners.")

    cursor.close()
    db.close()

if __name__ == "__main__":
    try:
        generate_mock_data()
    except Exception as e:
        print(f"Error generating mock data: {e}")
