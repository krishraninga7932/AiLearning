import sqlite3

# connect to sqlite
connection = sqlite3.connect("student.db")

# create a cursor object to insert record, create table
cursor = connection.cursor()

# create the table
table_info = """
CREATE TABLE IF NOT EXISTS STUDENT(
    NAME VARCHAR(25),
    CLASS VARCHAR(25),
    SECTION VARCHAR(25),
    MARKS INT
)
"""

cursor.execute(table_info)

# insert new records
cursor.execute("INSERT INTO STUDENT VALUES ('Aarav', 'Generative AI', 'A', 92)")
cursor.execute("INSERT INTO STUDENT VALUES ('Priya', 'Generative AI', 'B', 88)")
cursor.execute("INSERT INTO STUDENT VALUES ('Rohan', 'Full Stack', 'A', 79)")
cursor.execute("INSERT INTO STUDENT VALUES ('Sneha', 'Full Stack', 'B', 95)")
cursor.execute("INSERT INTO STUDENT VALUES ('Vikram', 'Cloud & DevOps', 'A', 84)")

# display all the records
print("The inserted records are:")
data = cursor.execute("SELECT * FROM STUDENT")
for row in data:
    print(row)

# commit changes and close the connection
connection.commit()
connection.close()
