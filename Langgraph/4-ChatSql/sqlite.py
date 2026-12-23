import psycopg

connection=psycopg.connect(
    host="localhost",
    port=5432,
    dbname="Aidb",
    user="postgres",
    password="12345"
)
cursor=connection.cursor()

# create table
cursor.execute("""
    CREATE TABLE IF NOT EXISTS students(
        id SERIAL PRIMARY KEY,
        name VARCHAR(100),
        age INTEGER
    )
""")


# insert data
cursor.execute("""
    
    INSERT INTO STUDENTS(name,age) VALUES('Rahul',20)               
               
""")

# display data
cursor.execute("SELECT * FROM students")

rows=cursor.fetchall()

for row in rows:
    print(row)

# save changes
connection.commit()

# close
cursor.close()
connection.close()