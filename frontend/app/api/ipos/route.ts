import type { NextRequest } from "next/server";
import { isSortKey, listIpos } from "@/lib/server/analytics";
import rules from "@/lib/server/data/rules.json";
import { QueryError, answer, cached, integer } from "@/lib/server/http";

export function GET(request: NextRequest) {
  return answer(() => {
    const query = request.nextUrl.searchParams;
    const sort = query.get("sort") ?? "listing_date";
    if (!isSortKey(sort)) throw new QueryError("sort", "This sort order is not known");
    const order = query.get("order") ?? "desc";
    if (order !== "asc" && order !== "desc") throw new QueryError("order", "Use asc or desc");
    const search = query.get("search") ?? undefined;
    if (search && search.length > 80) throw new QueryError("search", "Use up to 80 characters");
    const sector = query.get("sector") ?? undefined;
    if (sector && !rules.sectors.includes(sector)) {
      throw new QueryError("sector", "Choose a listed value");
    }
    return cached(
      listIpos({
        search,
        sector,
        year: integer(query, "year", 2000, 2100),
        sort,
        descending: order === "desc",
        page: integer(query, "page", 1, 10_000) ?? 1,
        pageSize: integer(query, "page_size", 1, 100) ?? 25,
      }),
    );
  });
}
