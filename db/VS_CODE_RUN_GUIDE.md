## Run this in VS Code (MySQL-compatible)

You have two easy options:

### Option A) Docker (recommended, no MySQL install needed)

1) Install **Docker Desktop**.

2) In VS Code, open the integrated terminal in the project root and run:

```bash
docker run --name gym-mysql -e MYSQL_ROOT_PASSWORD=root -p 3306:3306 -d mysql:8
```

3) Wait ~20–40 seconds, then execute the SQL file:

```bash
docker exec -i gym-mysql mysql -uroot -proot < "db/gym_management_mysql.sql"
```

4) Open an interactive MySQL shell (optional):

```bash
docker exec -it gym-mysql mysql -uroot -proot
```

Then in the MySQL prompt:

```sql
USE gym_management;
SELECT * FROM Trainer_Workload;
SELECT * FROM Activity_Log;
```

To stop/remove later:

```bash
docker stop gym-mysql
docker rm gym-mysql
```

---

### Option B) Install MySQL locally (Homebrew)

1) Install MySQL:

```bash
brew install mysql
```

2) Start MySQL:

```bash
brew services start mysql
```

3) Run the script:

```bash
mysql -uroot < "db/gym_management_mysql.sql"
```

> If your root user has a password, add `-p` and enter it when prompted.

---

### Option C) VS Code GUI (no terminal)

1) Install the VS Code extension **MySQL** (any popular one is fine).
2) Create a connection to:
   - Host: `localhost`
   - Port: `3306`
   - User: `root`
   - Password: `root` (if using Docker option)
3) Open `db/gym_management_mysql.sql`, select all, and run it from the extension’s “Run Query” command.

