import type { ReactNode } from "react";

export interface TableData {
  head: string[];
  rows: (string | number)[][];
}

/** A chart with a plain-language title and the same values as a table. */
export function Figure({
  title,
  note,
  children,
  table,
  wide,
}: {
  title: string;
  note?: ReactNode;
  children: ReactNode;
  table?: TableData;
  wide?: boolean;
}) {
  return (
    <figure className={wide ? "figure figure-wide" : "figure"}>
      <figcaption>
        <h3>{title}</h3>
        {note && <p>{note}</p>}
      </figcaption>
      {children}
      {table && (
        <details className="values">
          <summary>Show the values</summary>
          <div className="table-scroll" tabIndex={0} role="region" aria-label={`${title}, values`}>
            <table>
              <thead>
                <tr>
                  {table.head.map((cell, index) => (
                    <th key={cell} className={index ? "num" : undefined} scope="col">
                      {cell}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {table.rows.map((row, rowIndex) => (
                  <tr key={rowIndex}>
                    {row.map((cell, index) => (
                      <td key={index} className={index ? "num" : undefined}>
                        {cell}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </figure>
  );
}

export function CategoryTag({ category }: { category: string }) {
  return <span className={`tag tag-${category.toLowerCase().replace(" ", "-")}`}>{category}</span>;
}
