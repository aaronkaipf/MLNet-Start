using Microsoft.ML.Data;

public class MovieData{
    [LoadColumn(0)]
    public string Title {get;set;}

    [LoadColumn(1)]
    public string Genre {get;set;}

    [LoadColumn(2)]
    public bool IsLiked {get;set;}
}