using Microsoft.ML.Data;

public class MoviePrediction{
    [ColumnName("PredictedLabel")]
    public bool Prediction{get;set;}

    public float Score{get;set;}
}