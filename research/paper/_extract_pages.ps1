
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$doc = $word.Documents.Open("d:\erag\research\paper\Project_Report_ERAG_Adaptive_50Pages.docx")
$doc.Repaginate()
$totalPages = $doc.ComputeStatistics(2)
$doc.SaveAs([ref]"d:\erag\research\paper\Project_Report_ERAG_Adaptive_50Pages.pdf", [ref]17)

$res = @{
    total_pages = [int]$totalPages
    chapters = @{}
    sections = @{}
    tables = @{}
    figures = @{}
}

foreach ($p in $doc.Paragraphs) {
    $txt = $p.Range.Text.Trim()
    if ($txt.Length -eq 0) { continue }
    $adj = $p.Range.Information(1)
    $phys = $p.Range.Information(3)
    if ($txt -match '^CHAPTER - (\d+)$') {
        $res.chapters[$matches[1]] = [int]$adj
    } elseif ($txt -eq 'REFERENCES') {
        $res.chapters['REFERENCES'] = [int]$adj
    } elseif ($txt -match '^\d+\.\d+\s+') {
        $res.sections[$txt] = [int]$adj
    } elseif ($txt -match '^Table \d+\.\d+:') {
        $res.tables[$txt] = [int]$adj
    } elseif ($txt -match '^Figure \d+\.\d+:') {
        $res.figures[$txt] = [int]$adj
    }
}

$doc.Close($false)
$word.Quit()
$res | ConvertTo-Json -Depth 4 | Set-Content -Path "d:\erag\research\paper\_page_map.json" -Encoding UTF8
