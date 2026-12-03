# Chinook Database — Data Structure

`chinook.sqlite` is the well-known **Chinook** sample database: a fictional **digital
music store**. It models a music catalog (artists → albums → tracks), customer
sales (invoices and line items), and the staff who support those customers.

- **File:** `data/chinook.sqlite` (~1 MB, SQLite 3)
- **Tables:** 11
- **Sales window:** 2021-01-01 → 2025-12-22
- **Total revenue:** $2,328.60 across 412 invoices

## Provenance & verification

This schema was cross-checked against the **canonical upstream source**,
[`lerocha/chinook-database`](https://github.com/lerocha/chinook-database) (the
project that defines Chinook), by diffing the local `.schema` output against the
official [`Chinook_Sqlite.sql`](https://raw.githubusercontent.com/lerocha/chinook-database/master/ChinookDatabase/DataSources/Chinook_Sqlite.sql).

- **Structure: identical.** All 11 tables, every column, primary key, and
  foreign key match the canonical definition exactly.
- **Volume: identical.** Row counts (3,503 tracks, 412 invoices, 2,240 invoice
  lines, 8,715 playlist-tracks, etc.) are the stock Chinook counts.
- **Naming variant.** Chinook ships in two flavors. The popular
  [sqlitetutorial.net](https://www.sqlitetutorial.net/sqlite-sample-database/)
  build uses pluralized snake_case names (`employees`, `invoice_items`,
  `tracks`). This database uses the **official `lerocha` singular PascalCase**
  names (`Employee`, `InvoiceLine`, `Track`) — which is what this document
  reflects.
- **Only deviation — shifted dates.** Upstream invoices span 2009-01-01 →
  2013-12-22; this copy spans **2021-01-01 → 2025-12-22**, an exact **+12-year
  shift** to make the data look recent. This is a data change only; the schema
  is untouched.

## Entity-Relationship Diagram

```mermaid
---
config:
  layout: elk
---
erDiagram
    Artist        ||--o{ Album         : "creates"
    Album         ||--o{ Track         : "contains"
    Genre         ||--o{ Track         : "classifies"
    MediaType     ||--o{ Track         : "formats"
    Playlist      ||--o{ PlaylistTrack : "groups"
    Track         ||--o{ PlaylistTrack : "appears in"
    Track         ||--o{ InvoiceLine   : "sold as"
    Invoice       ||--o{ InvoiceLine   : "itemizes"
    Customer      ||--o{ Invoice       : "places"
    Employee      ||--o{ Customer      : "supports"
    Employee      ||--o{ Employee      : "manages"

    Artist {
        int     ArtistId PK
        string  Name
    }
    Album {
        int     AlbumId PK
        string  Title
        int     ArtistId FK
    }
    Track {
        int     TrackId PK
        string  Name
        int     AlbumId FK
        int     MediaTypeId FK
        int     GenreId FK
        string  Composer
        int     Milliseconds
        int     Bytes
        numeric UnitPrice
    }
    Genre {
        int     GenreId PK
        string  Name
    }
    MediaType {
        int     MediaTypeId PK
        string  Name
    }
    Playlist {
        int     PlaylistId PK
        string  Name
    }
    PlaylistTrack {
        int     PlaylistId PK, FK
        int     TrackId PK, FK
    }
    Invoice {
        int     InvoiceId PK
        int     CustomerId FK
        datetime InvoiceDate
        string  BillingAddress
        string  BillingCity
        string  BillingState
        string  BillingCountry
        string  BillingPostalCode
        numeric Total
    }
    InvoiceLine {
        int     InvoiceLineId PK
        int     InvoiceId FK
        int     TrackId FK
        numeric UnitPrice
        int     Quantity
    }
    Customer {
        int     CustomerId PK
        string  FirstName
        string  LastName
        string  Company
        string  Address
        string  City
        string  State
        string  Country
        string  PostalCode
        string  Phone
        string  Fax
        string  Email
        int     SupportRepId FK
    }
    Employee {
        int     EmployeeId PK
        string  LastName
        string  FirstName
        string  Title
        int     ReportsTo FK
        datetime BirthDate
        datetime HireDate
        string  Address
        string  City
        string  State
        string  Country
        string  PostalCode
        string  Phone
        string  Fax
        string  Email
    }
```

## The three clusters

The schema groups into three connected areas, bridged by `Track` and `Customer`.

### 1. Music catalog
`Artist` → `Album` → `Track`, with each `Track` also classified by a `Genre` and
stored in a `MediaType`. Tracks are grouped into `Playlist`s through the
`PlaylistTrack` junction table (many-to-many).

### 2. Sales
A `Customer` places `Invoice`s; each invoice is broken into `InvoiceLine` rows,
and every line references the purchased `Track`. This is the bridge from sales
back into the catalog: **Invoice → InvoiceLine → Track**.

### 3. Staff
`Employee` is self-referential via `ReportsTo` (org hierarchy). Each `Customer`
is assigned a support rep through `Customer.SupportRepId → Employee`.

## Tables

| Table           | Rows  | ID range (PK)    | Description                                                    | Example row                                              |
| --------------- | ----- | ---------------- | ------------------------------------------------------------- | -------------------------------------------------------- |
| `Artist`        | 275   | 1 – 275          | Recording artists / bands.                                    | `AC/DC`; `Metallica`                                     |
| `Album`         | 347   | 1 – 347          | Albums, each belonging to one `Artist`.                       | `For Those About To Rock We Salute You` (Artist 1)       |
| `Track`         | 3,503 | 1 – 3,503        | Individual songs; links to `Album`, `Genre`, `MediaType`.     | `Balls to the Wall` (Album 2, Genre Rock)                |
| `Genre`         | 25    | 1 – 25           | Musical genres (Rock, Latin, Metal, Jazz, …).                 | `Rock`; `Metal`; `Latin`                                 |
| `MediaType`     | 5     | 1 – 5            | File/encoding formats (MPEG, AAC, …).                         | `MPEG audio file`; `AAC audio file`                      |
| `Playlist`      | 18    | 1 – 18           | Named playlists.                                              | `Music`; `Classical`                                     |
| `PlaylistTrack` | 8,715 | — (composite PK) | Junction table: which tracks belong to which playlists (M:N). | `(PlaylistId 1, TrackId 3402)`                           |
| `Invoice`       | 412   | 1 – 412          | Customer orders, with billing address and total.             | Invoice 2 → Oslo, Norway, `$3.96`                        |
| `InvoiceLine`   | 2,240 | 1 – 2,240        | Line items of each invoice; one purchased track per line.     | Invoice 1 → Track 2, `$0.99` × 1                         |
| `Customer`      | 59    | 1 – 59           | Customers across 24 countries; each has a support rep.        | `Luís Gonçalves` (Brazil); `Leonie Köhler` (Germany)     |
| `Employee`      | 8     | 1 – 8            | Staff; self-referential management hierarchy.                 | `Andrew Adams` — General Manager; `Jane Peacock` — Agent |

All primary keys are contiguous integers from `1` to the row count (no gaps);
`PlaylistTrack` has no surrogate ID — its key is the composite `(PlaylistId,
TrackId)`.

## Foreign-key relationships

| Child table     | Column        | → References          |
| --------------- | ------------- | --------------------- |
| `Album`         | `ArtistId`    | `Artist.ArtistId`     |
| `Track`         | `AlbumId`     | `Album.AlbumId`       |
| `Track`         | `GenreId`     | `Genre.GenreId`       |
| `Track`         | `MediaTypeId` | `MediaType.MediaTypeId` |
| `PlaylistTrack` | `PlaylistId`  | `Playlist.PlaylistId` |
| `PlaylistTrack` | `TrackId`     | `Track.TrackId`       |
| `Invoice`       | `CustomerId`  | `Customer.CustomerId` |
| `InvoiceLine`   | `InvoiceId`   | `Invoice.InvoiceId`   |
| `InvoiceLine`   | `TrackId`     | `Track.TrackId`       |
| `Customer`      | `SupportRepId`| `Employee.EmployeeId` |
| `Employee`      | `ReportsTo`   | `Employee.EmployeeId` (self) |

## Staff hierarchy

```mermaid
---
config:
  layout: elk
---
flowchart TD
    A["Andrew Adams<br/><i>General Manager</i><br/>#1"]
    N["Nancy Edwards<br/><i>Sales Manager</i><br/>#2"]
    M["Michael Mitchell<br/><i>IT Manager</i><br/>#6"]
    J["Jane Peacock<br/><i>Sales Support Agent</i><br/>#3"]
    P["Margaret Park<br/><i>Sales Support Agent</i><br/>#4"]
    S["Steve Johnson<br/><i>Sales Support Agent</i><br/>#5"]
    R["Robert King<br/><i>IT Staff</i><br/>#7"]
    L["Laura Callahan<br/><i>IT Staff</i><br/>#8"]

    A --> N
    A --> M
    N --> J
    N --> P
    N --> S
    M --> R
    M --> L

    classDef gm  fill:#1e293b,stroke:#0f172a,color:#ffffff;
    classDef mgr fill:#475569,stroke:#1e293b,color:#ffffff;
    classDef rep fill:#2563eb,stroke:#1d4ed8,color:#ffffff;
    classDef it  fill:#94a3b8,stroke:#64748b,color:#0f172a;

    class A gm;
    class N,M mgr;
    class J,P,S rep;
    class R,L it;
```

Edges follow `Employee.ReportsTo`. The three **blue** nodes are the Sales
Support Agents (Jane, Margaret, Steve) — the support reps assigned to all 59
customers via `Customer.SupportRepId`. The `#n` labels are `EmployeeId` values.
