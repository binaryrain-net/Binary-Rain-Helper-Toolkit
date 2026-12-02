# binaryrain-fabric-local-pyspark

Run Microsoft Fabric PySpark code on your own machine without paying for capacity on every run.

The package gives you a local Spark session. The first time your code reads a lakehouse table, a lakehouse file, or a Fabric SQL endpoint query, the data is downloaded to a cache folder in your project. Every later run reads from that folder and does not touch Fabric.

## Installation

```bash
pip install binaryrain-fabric-local-pyspark
```

Requirements:

- Python 3.12 or newer.
- Java 17 or newer, with `JAVA_HOME` set. PySpark needs it to start.
- ODBC Driver 18 for SQL Server, only if you use `spark.sql(...)` against the Fabric SQL endpoint.
- An Azure sign-in that can read the lakehouse, for example `az login`. The package uses `DefaultAzureCredential`.

## Quick start

Set the environment variables before you import the package. The cache location is read at import time.

```bash
FABRIC_WORKSPACE_ID=<workspace id or name>
FABRIC_LAKEHOUSE_ID=<lakehouse id or name>
FABRIC_SERVER=<sql endpoint host>.datawarehouse.fabric.microsoft.com
FABRIC_DEFAULT_DATABASE=<lakehouse name>
```

```python
from binaryrain_fabric_local_pyspark.spark import get_local_spark

spark = get_local_spark()

# Delta table in the default lakehouse, cached as parquet.
customers = spark.read.parquet("Tables/dbo/kunden")

# File or folder under Files, cached as is.
orders = spark.read.parquet("Files/onPrem/mssql/Orders.parquet")

# Text file or folder under Files, one row per line in the "value" column.
lines = spark.read.text("Files/raw/export.csv")

# Full abfss URI, any workspace or lakehouse you can read.
other = spark.read.parquet(
    "abfss://<workspace>@onelake.dfs.fabric.microsoft.com/<lakehouse>/Tables/dbo/kunden"
)

# T-SQL against the SQL endpoint. The result is cached by query text.
top = spark.sql("SELECT TOP 100 * FROM dbo.kunden")
```

`get_local_spark()` returns a normal `SparkSession` with a few changes. `spark.read.parquet(...)` and `spark.read.text(...)` resolve Fabric paths through the cache, `spark.sql(...)` runs your query on the Fabric SQL endpoint when you pass no parameters, and writes to lakehouse paths and tables go to the cache, see [Writes](#writes).

The Fabric SQL endpoint speaks T-SQL, not Spark SQL. If you pass `args` or keyword parameters, `spark.sql` skips the endpoint and runs on local Spark instead.

Temp views work too. When the session has at least one temp view, `spark.sql` first runs the query on local Spark. If local Spark cannot parse the query, for example because of T-SQL syntax like `TOP 100`, or cannot find a referenced table, for example a name like `lh_gold.dbo.kunden`, the query goes to the Fabric SQL endpoint as before. Any other error, such as a missing column on a temp view, is raised directly.

```python
spark.read.parquet("Files/onPrem/mssql/Kunden.parquet").createOrReplaceTempView("REGIO_MAPPING")

# Runs on local Spark against the temp view.
mapping = spark.sql("SELECT Kundennummer FROM REGIO_MAPPING WHERE Kundennummer IS NOT NULL")
```

Paths that are not Fabric paths, such as `C:\data\file.parquet`, are passed through unchanged.

Fabric notebooks provide a global `display` function. Import the local version to use the same calls outside Fabric:

```python
from binaryrain_fabric_local_pyspark.display import display

display(mapping)  # Spark DataFrame, first 1000 rows
display(mapping, summary=True)  # Spark DataFrame.summary() statistics
display(pandas_frame)  # pandas DataFrame, describe() when summary=True
display(rows)  # List of Rows, dicts or named tuples
display(widget)  # Any IPython widget or object
```

In Jupyter it renders through IPython. Without IPython it prints to the console.

`spark.table(...)` returns a Spark DataFrame, not a pandas DataFrame. If a notebook
data viewer raises `ValueError: DataFrame constructor not properly called!`, use the
local `display` function above or convert a bounded sample before opening it in the
viewer:

```python
customers = spark.table("lh_gold.dbo.customers")
customers_preview = customers.limit(1000).toPandas()
```

Open `customers_preview` in the viewer. `toPandas()` collects rows on the driver, so
avoid converting a full table that may not fit in memory.

## Notebook credentials

Import the local `notebookutils` in your notebook's `local-dev` cell. This replaces the
notebook variable, not Fabric's installed module. Remove that cell when publishing to
Fabric, where the built-in `notebookutils` provides the same call.

```python
from binaryrain_fabric_local_pyspark import notebookutils

secret_value = notebookutils.credentials.getSecret(
    "https://myvault.vault.azure.net/",
    "db-password",
)
```

Only `credentials.getSecret` is implemented. It accepts the Key Vault HTTPS endpoint
and secret name, and returns the latest version's plaintext value as a string.
It uses the same `DefaultAzureCredential` as the package's Fabric reads, such as your
Azure CLI identity after `az login`. No Spark session or Fabric environment variables
are required.

Your local identity needs secret Get access, for example the Key Vault Secrets User
role, and network access through the vault's firewall or private endpoint.
Fabric workspace Viewer access alone does not grant Key Vault access.

Every call reads Key Vault directly. Secret values are never written to the data cache
or logged by this module. Unlike Fabric, the local replacement does not redact
notebook output. Do not print, display or persist secret values.

## Writes

Writes to a lakehouse go to the local cache, never to OneLake. Your local runs cannot overwrite production data, and you need no Delta Lake or Hadoop setup.

```python
customers.write.mode("overwrite").option("overwriteSchema", "true").format("delta").saveAsTable(
    "lh_gold.dbo.customers"
)

# Reads the table you just wrote from the cache.
gold = spark.table("lh_gold.dbo.customers")
```

- `saveAsTable` always writes to the cache. `customers` and `dbo.customers` use the default lakehouse. `lh_gold.dbo.customers` uses the lakehouse named `lh_gold` in the default workspace, and `ws.lh_gold.dbo.customers` also names the workspace. A missing schema means `dbo`.
- `save` and `parquet` write to the cache when the path is an abfss URI or a relative path such as `Tables/dbo/x` or `Files/out`. Local paths go to Spark unchanged.
- `delta` and `parquet` formats are stored as parquet files. Other formats raise `FabricWriteError`. Without a format, `delta` is used, like in Fabric.
- Save modes behave like Spark. `overwrite` replaces the data, `append` adds files, `ignore` skips existing targets, and the default mode fails when the target exists.
- `append` checks that columns, types and `partitionBy` columns match. Set `option("mergeSchema", "true")` to allow new or changed columns.
- `partitionBy` writes `column=value` folders, which are read back as columns.
- `spark.table` and `spark.read.table` read local Spark tables and temp views first, then resolve Fabric table names through the cache. Uncached tables are downloaded from OneLake as Parquet. For example, `spark.table("LH_Silver.src_banqpro.KTO")` uses `FABRIC_WORKSPACE_ID` and reads `LH_Silver.Lakehouse/Tables/src_banqpro/KTO`. Set `FABRIC_CACHE_REFRESH=1` to download again. Authentication and download errors propagate instead of being replaced by Spark namespace errors.

## What gets cached

| Source | Example input | How it is stored |
| --- | --- | --- |
| Delta table | `Tables/dbo/kunden` | Current table version written as parquet files |
| File or folder | `Files/raw/orders.parquet` | Downloaded byte for byte |
| Text file or folder | `spark.read.text("Files/raw/export.csv")` | Downloaded byte for byte, like any other file |
| SQL query | `spark.sql("SELECT ...")` | One parquet file, named by a SHA-256 hash of server and query text |
| Temp view query | `spark.sql("SELECT ... FROM MY_VIEW")` | Not cached. It runs on local Spark against data that is already cached |
| Local write | `df.write.saveAsTable("lh_gold.dbo.x")` | Parquet files, optionally in `column=value` folders |

Default layout:

```text
<project>/.cache/
    fabric/<workspace>/<lakehouse>/<Tables|Files>/<relative path>
    fabric/<workspace>/<lakehouse name>.Lakehouse/Tables/<schema>/<table>
    sql/<hash>.parquet
    spark.log
```

The second line is for tables written with a lakehouse name, such as `lh_gold.dbo.x`.

Cached folders are read file by file, so Spark on Windows needs no `winutils.exe` or `hadoop.dll`.

A cache hit never checks Fabric. If the remote data changes, refresh the cache yourself (see below).

Downloads go to a `.tmp` path first and are moved into place when they finish, so a failed download does not leave a half-written cache entry. Add `.cache/` to your project's `.gitignore`.

## Configuration

All settings are environment variables.

| Variable | Purpose | Default |
| --- | --- | --- |
| `FABRIC_WORKSPACE_ID` | Workspace for relative paths like `Tables/...` | none, required for relative paths |
| `FABRIC_LAKEHOUSE_ID` | Lakehouse for relative paths like `Tables/...` | none, required for relative paths |
| `FABRIC_SERVER` | SQL endpoint host for `spark.sql` | none, required for `spark.sql` |
| `FABRIC_DEFAULT_DATABASE` | Database on the SQL endpoint | `default` |
| `FABRIC_CACHE_DIR` | Root folder for table and file cache | `<cwd>/.cache/fabric` |
| `FABRIC_CACHE_REFRESH` | Set to `1` to download again instead of reading the cache | unset |
| `FABRIC_SPARK_DEBUG` | Set to `1` for verbose Spark output | unset |

The default cache folder is relative to the directory you start Python from. Run your script from the project root, or set `FABRIC_CACHE_DIR` to an absolute path. `spark.log` and the `sql` cache sit one level above `FABRIC_CACHE_DIR`.

The package does not load `.env` files for you. Load them first, for example with `python-dotenv`, and do it before importing the package.

### Workspace and lakehouse names

OneLake rejects paths that mix a workspace GUID with a lakehouse name such as `LH_Silver.Lakehouse`. On a cache miss, the package therefore looks up workspace and lakehouse names through the Fabric REST API and downloads with the GUIDs. The `.Lakehouse` suffix is optional. GUIDs pass through without a lookup.

The lookup uses the same Azure credential as the downloads and needs at least Viewer access to the workspace. Listings are kept in memory for the session. Call `binaryrain_fabric_local_pyspark.lakehouses.clear_cache()` after renaming a lakehouse.

The cache stays keyed by the name you wrote, so cache hits need no network call and existing caches stay valid.

```python
from binaryrain_fabric_local_pyspark.lakehouses import resolve_lakehouse_id, resolve_workspace_id

workspace_id = resolve_workspace_id("My Workspace")
lakehouse_id = resolve_lakehouse_id(workspace_id, "LH_Silver")
```

## Refreshing the cache

Set `FABRIC_CACHE_REFRESH=1` to refresh everything for one run. To refresh a single table or file, call the helpers directly:

```python
from binaryrain_fabric_local_pyspark.fabric import cache_file, cache_table, resolve_local_path

cache_table("Tables/dbo/kunden", refresh=True)
cache_file("Files/raw/orders.parquet", refresh=True)

# Returns a local path for Fabric inputs, the same string for anything else.
local_path = resolve_local_path("Tables/dbo/kunden")
```

You can also delete the folder under `.cache`.

## Errors

Every error the package raises on purpose derives from `FabricLocalSparkError` in `binaryrain_fabric_local_pyspark.exceptions`.

| Exception | Raised when |
| --- | --- |
| `FabricConfigurationError` | A required environment variable is missing, or a path is in the wrong area, such as a `Files/` path given to `cache_table`. Also a `ValueError`. |
| `FabricAuthenticationError` | No Azure token is available, or Fabric rejects the credentials. |
| `FabricDownloadError` | Reading a table or file from OneLake fails. |
| `FabricCacheError` | The cache folder or SQL result file cannot be written. |
| `FabricWriteError` | A write uses an unsupported format, targets an existing table in the default mode, or appends a different schema or partitioning. |
| `FabricQueryError` | The SQL endpoint connection or query fails, or the engine cannot be created. |
| `FabricSecretError` | Key Vault denies secret access, a secret request fails, or the response has no value. |
| `SparkLaunchError` | The Spark JVM does not start. Usually Java is missing or `JAVA_HOME` is wrong. |

A path that does not exist in the lakehouse, or a workspace or lakehouse name the REST API does not know, raises the built-in `FileNotFoundError`. A malformed abfss URI raises `ValueError`.

`notebookutils.credentials.getSecret` raises `FabricConfigurationError` for invalid
inputs, `FabricAuthenticationError` for authentication failures, and `FileNotFoundError`
when the vault or secret does not exist. Azure exception details are retained as the cause.

```python
from binaryrain_fabric_local_pyspark.exceptions import FabricAuthenticationError

try:
    df = spark.read.parquet("Tables/dbo/kunden")
except FabricAuthenticationError:
    print("Run 'az login' and try again.")
```

## Modules

| Module | Contents |
| --- | --- |
| `spark` | `get_local_spark`, plus the `SparkSession`, `DataFrameReader` and `DataFrameWriter` subclasses. Their implementations are in `spark.session`, `spark.reader` and `spark.writer` |
| `fabric` | `parse_fabric_path`, `parse_table_name`, `resolve_local_path`, `cache_table`, `cache_file`, `write_cache` |
| `lakehouses` | `resolve_workspace_id`, `resolve_lakehouse_id`, `resolve_remote_path`, `clear_cache` |
| `sql` | `get_fabric_engine`, `get_fabric_table_from_lakehouse` |
| `auth` | `get_token` |
| `notebookutils.credentials` | `getSecret`, a local replacement that reads Azure Key Vault |
| `schemas` | `FabricPath` |
| `exceptions` | The exception classes above |
| `config` | Environment variables and constants |
| `display` | `display`, a local stand in for the Fabric notebook function |

## Limits

- Tables are cached as plain parquet. Read them with `spark.read.parquet`, not `format("delta")`.
- Only `spark.read.parquet` and `spark.read.text` are wired to the cache. Other readers such as `csv` or `json` get no Fabric path resolution.
- `spark.read.text` accepts only `Files` paths. A `Tables` path raises `FabricConfigurationError`, because tables are cached as parquet.
- Wildcards such as `Files/raw/*.txt` are not supported. Pass the folder instead. Files and folders whose names start with `_` or `.` are skipped.
- A single `spark.sql` query cannot join a temp view with a table that exists only on the SQL endpoint. Load that table with `spark.read.parquet` and register it as a temp view first.
- `display` renders a static table. It has no interactive chart view like Fabric.
- The cache has no expiry and no size limit.
- The package only reads from Fabric. Writes go to the local cache and never reach OneLake or the SQL endpoint.
- `spark.sql` does not see tables you wrote locally. It queries the Fabric SQL endpoint, which has the production data. Use `spark.table(...)`, or register the table as a temp view first.
- `FABRIC_CACHE_REFRESH=1` and `cache_table(..., refresh=True)` replace locally written tables with the Fabric version.
- `lh_gold.dbo.x` and `Tables/dbo/x` are cached in different folders, even when `lh_gold` is your default lakehouse. The same holds for a lakehouse referenced once by name and once by GUID.
- A name that matches several workspaces or lakehouses raises `FabricConfigurationError`. Use the GUID instead.
- Writes collect the whole DataFrame on the driver, so very large writes need enough memory.
- `insertInto` and `writeTo` are not redirected. Delta options such as `overwriteSchema` and `replaceWhere` are ignored.
- A `spark.read.parquet` call with several Fabric paths lists folders in Spark, which needs Hadoop's native libraries on Windows. Read one path per call instead. `spark.read.text` has no such limit, because it lists each cached folder itself.

## License

See [LICENSE](LICENSE).
