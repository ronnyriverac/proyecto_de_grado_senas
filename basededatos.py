import pymysql

def get_connection():
    return pymysql.connect(
        host='localhost',
        user='root',
        password='',
        db='proyecto_plataforma',
        port=3306,
        cursorclass=pymysql.cursors.DictCursor
    )
